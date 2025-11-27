import asyncio
import time
import uuid
import logging
import torch
import uvicorn
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any, Union
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from transformers import AutoModelForCausalLM, AutoTokenizer
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ==========================================
# 1. CONFIGURATION & LOGGING
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("llm-server")

class Settings(BaseSettings):
    # Model Configuration
    MODEL_ID: str = "gpt2"  # Change to "meta-llama/Llama-2-7b-chat-hf" etc.
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE: str = "float16" if torch.cuda.is_available() else "float32"
    
    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Batching / Throughput Configuration
    BATCH_SIZE: int = 8          # Max requests to process at once
    BATCH_TIMEOUT: float = 0.05  # Max time (seconds) to wait for a full batch
    MAX_QUEUE_SIZE: int = 128    # Max pending requests before rejecting (Backpressure)
    
    # Safety
    MAX_TOKENS_LIMIT: int = 2048

settings = Settings()

# ==========================================
# 2. DATA MODELS (OpenAI Compatible)
# ==========================================
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = settings.MODEL_ID
    messages: List[Message]
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: Dict[str, int]

# ==========================================
# 3. INFERENCE ENGINE (The Core Logic)
# ==========================================
class BatchItem:
    """Represents a single request in the batch queue."""
    def __init__(self, uid: str, prompt: str, params: dict, future: asyncio.Future):
        self.uid = uid
        self.prompt = prompt
        self.params = params
        self.future = future

class ModelEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.queue = asyncio.Queue(maxsize=settings.MAX_QUEUE_SIZE)
        self.running = False
        self.batch_loop_task = None

    def load_model(self):
        logger.info(f"Loading model {settings.MODEL_ID} on {settings.DEVICE}...")
        try:
            dtype = getattr(torch, settings.DTYPE)
            self.tokenizer = AutoTokenizer.from_pretrained(settings.MODEL_ID)
            
            # Ensure tokenizer has a pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.model = AutoModelForCausalLM.from_pretrained(
                settings.MODEL_ID,
                torch_dtype=dtype,
                trust_remote_code=True
            ).to(settings.DEVICE)
            self.model.eval()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.critical(f"Failed to load model: {e}")
            raise RuntimeError("Model loading failed")

    async def start_batcher(self):
        """Starts the background loop that continuously processes batches."""
        self.running = True
        self.batch_loop_task = asyncio.create_task(self.batch_loop())
        logger.info("Batching engine started.")

    async def stop_batcher(self):
        """Stops the background loop."""
        self.running = False
        if self.batch_loop_task:
            await self.batch_loop_task
        logger.info("Batching engine stopped.")

    @retry(
        stop=stop_after_attempt(3), 
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def _run_inference_batch(self, batch: List[BatchItem]):
        """
        Runs the actual model inference in a thread-safe manner.
        Includes retry logic for transient CUDA/Memory errors.
        """
        if not batch:
            return

        prompts = [item.prompt for item in batch]
        
        # Tokenization (padding is crucial for batching)
        inputs = self.tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=settings.MAX_TOKENS_LIMIT
        ).to(settings.DEVICE)

        # We use the params from the first request for the whole batch for simplicity
        # In a more advanced version, you'd group batches by params.
        gen_kwargs = {
            "max_new_tokens": batch[0].params.get("max_tokens", 100),
            "do_sample": True,
            "temperature": batch[0].params.get("temperature", 0.7),
            "pad_token_id": self.tokenizer.pad_token_id
        }

        try:
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
            
            # Decode outputs
            decoded_outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

            # Resolve futures
            for i, item in enumerate(batch):
                # Simple logic to strip prompt from output if needed
                generated_text = decoded_outputs[i]
                # Removing prompt from response often needed for chat models
                if generated_text.startswith(item.prompt):
                    generated_text = generated_text[len(item.prompt):]
                
                if not item.future.done():
                    item.future.set_result(generated_text)
                    
        except RuntimeError as e:
            # Handle OOM or CUDA errors specifically
            if "out of memory" in str(e):
                torch.cuda.empty_cache()
                logger.error("CUDA OOM detected. Clearing cache and retrying.")
            raise e
        except Exception as e:
            logger.error(f"Batch inference failed: {e}")
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(e)
            raise e

    async def batch_loop(self):
        """
        The heartbeat of the server. 
        Collects requests into batches and delegates to _run_inference_batch.
        """
        while self.running:
            batch: List[BatchItem] = []
            
            # 1. Wait for the first item
            try:
                # Wait for at least one item
                item = await self.queue.get()
                batch.append(item)
                
                # 2. Opportunistically collect more items up to batch size or timeout
                start_time = time.time()
                while len(batch) < settings.BATCH_SIZE:
                    remaining_time = settings.BATCH_TIMEOUT - (time.time() - start_time)
                    if remaining_time <= 0:
                        break
                    
                    try:
                        # Non-blocking get with timeout
                        item = await asyncio.wait_for(self.queue.get(), timeout=remaining_time)
                        batch.append(item)
                    except asyncio.TimeoutError:
                        break
                
                # 3. Process the batch (Offload to thread to not block event loop)
                if batch:
                    # Run CPU-bound/GPU-bound code in a separate thread
                    await asyncio.to_thread(self._run_inference_batch, batch)
                    
            except Exception as e:
                logger.error(f"Error in batch loop: {e}")
                # Don't crash the loop
                await asyncio.sleep(0.1)

    async def predict(self, prompt: str, params: dict) -> str:
        """Entry point for the API to request inference."""
        if self.queue.full():
            raise HTTPException(status_code=503, detail="Server overloaded, try again later.")
            
        future = asyncio.get_running_loop().create_future()
        item = BatchItem(uid=str(uuid.uuid4()), prompt=prompt, params=params, future=future)
        
        await self.queue.put(item)
        
        # Wait for the result
        return await future

# Initialize Engine Global
engine = ModelEngine()

# ==========================================
# 4. FASTAPI APP LIFECYCLE & ROUTES
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    engine.load_model()
    await engine.start_batcher()
    yield
    # Shutdown
    await engine.stop_batcher()

app = FastAPI(title="Production LLM Server", version="1.0.0", lifespan=lifespan)

# Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"message": "Internal Server Error", "details": str(exc)},
    )

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """
    Standard OpenAI-compatible endpoint.
    """
    # 1. Format prompt (Naive concatenation, ideally use apply_chat_template)
    # Using the tokenizer's chat template if available is better practice
    try:
        if hasattr(engine.tokenizer, "apply_chat_template"):
            prompt = engine.tokenizer.apply_chat_template(
                [msg.dict() for msg in request.messages], 
                tokenize=False, 
                add_generation_prompt=True
            )
        else:
            # Fallback simple formatting
            prompt = ""
            for msg in request.messages:
                prompt += f"{msg.role}: {msg.content}\n"
            prompt += "assistant: "
    except Exception as e:
        logger.warning(f"Chat template failed, falling back: {e}")
        prompt = request.messages[-1].content

    # 2. Run Inference (Async wait for batcher)
    params = {
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p
    }
    
    try:
        generated_text = await engine.predict(prompt, params)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # 3. Construct Response
    return ChatCompletionResponse(
        id=str(uuid.uuid4()),
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=Message(role="assistant", content=generated_text),
                finish_reason="stop"
            )
        ],
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0} # Usage counting skipped for brevity
    )

@app.get("/health")
async def health():
    return {"status": "healthy", "queue_size": engine.queue.qsize()}

# ==========================================
# 5. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    uvicorn.run(
        "llm_server:app", 
        host=settings.HOST, 
        port=settings.PORT, 
        reload=False,
        workers=1  # Important: Use 1 worker for GPU models to avoid memory duplication
    )