# Python Learning Guide: Real-World Patterns from nanochat

This guide teaches fundamental and intermediate Python concepts using real code from the [nanochat](https://github.com/karpathy/nanochat) repository — a from-scratch GPT training codebase. Every example is taken directly from production ML code, so you learn Python the way it's actually used.

---

## Table of Contents

1. [Classes and Inheritance](#1-classes-and-inheritance)
2. [Dataclasses](#2-dataclasses)
3. [Decorators](#3-decorators)
4. [Context Managers](#4-context-managers)
5. [Comprehensions (List, Dict, Set)](#5-comprehensions-list-dict-set)
6. [Lambda Functions](#6-lambda-functions)
7. [F-Strings](#7-f-strings)
8. [Tuple Unpacking](#8-tuple-unpacking)
9. [Dictionary Patterns](#9-dictionary-patterns)
10. [Closures and Nested Functions](#10-closures-and-nested-functions)
11. [Generators and `yield`](#11-generators-and-yield)
12. [Exception Handling](#12-exception-handling)
13. [Class Methods and Alternative Constructors](#13-class-methods-and-alternative-constructors)
14. [The `functools` Module](#14-the-functools-module)
15. [Assertions for Defensive Programming](#15-assertions-for-defensive-programming)
16. [String Formatting and Constants](#16-string-formatting-and-constants)
17. [Type Annotations](#17-type-annotations)

---

## 1. Classes and Inheritance

Python classes let you bundle data and behavior together. Inheritance lets you build on existing classes.

### Basic class with `__init__`

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
class KVCache:
    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim,
                                   device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim,
                                   device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.prev_embedding = None

    def reset(self):
        """Reset cache to empty state."""
        self.cache_seqlens.zero_()
        self.prev_embedding = None
```

**Key concepts:**
- `__init__` is the constructor — called when you create an instance
- `self` refers to the instance being created
- Instance attributes (`self.batch_size`, etc.) store per-object data
- Methods are functions defined inside the class that operate on `self`

### Inheritance: extending a parent class

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))
```

**Key concepts:**
- `Linear` inherits from `nn.Linear` — it gets all of `nn.Linear`'s behavior for free
- It overrides `forward()` to add custom dtype casting
- `self.weight` comes from the parent class

### Composing classes: the Block pattern

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x
```

**Key concepts:**
- `super().__init__()` calls the parent's constructor
- Composition: `Block` *contains* an `Attention` and an `MLP`, rather than inheriting from them
- This is the "has-a" vs "is-a" distinction — a core OOP design pattern

---

## 2. Dataclasses

Dataclasses reduce boilerplate for classes that mainly hold data.

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
from dataclasses import dataclass

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
```

**Key concepts:**
- `@dataclass` automatically generates `__init__`, `__repr__`, and `__eq__`
- Each field has a type annotation and a default value
- You can instantiate it like: `config = GPTConfig(n_layer=24, n_embd=1024)`
- Fields without defaults must come before fields with defaults

**Converting dataclasses to dicts** — from [`scripts/base_train.py`](../scripts/base_train.py):

```python
from dataclasses import asdict

model_config = GPTConfig(n_layer=20, n_embd=1280)
config_dict = asdict(model_config)  # {'sequence_len': 2048, 'vocab_size': 32768, ...}
```

---

## 3. Decorators

Decorators wrap functions or methods to modify their behavior.

### `@torch.no_grad()` — disabling gradient computation

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
@torch.no_grad()
def init_weights(self):
    """Initialize model weights without tracking gradients."""
    torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
    # ... more initialization
```

### `@torch.inference_mode()` — optimized inference context

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """Sample a single next token from given logits."""
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    # ...
```

### `@torch.compile` — JIT compilation

From [`nanochat/optim.py`](../nanochat/optim.py):

```python
@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, ...):
    """Fused AdamW step compiled into a single GPU kernel."""
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    # ...
```

### `@classmethod` — alternative constructors

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
class RustBPETokenizer:
    def __init__(self, enc, bos_token):
        self.enc = enc
        self.bos_token_id = self.encode_special(bos_token)

    @classmethod
    def from_directory(cls, tokenizer_dir):
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
        return cls(enc, "<|bos|>")

    @classmethod
    def from_pretrained(cls, tiktoken_name):
        enc = tiktoken.get_encoding(tiktoken_name)
        return cls(enc, "<|endoftext|>")
```

**Key concepts:**
- `@classmethod` receives the class (`cls`) instead of an instance (`self`)
- Useful for providing multiple ways to create an object
- `cls(...)` calls the class constructor, so subclasses work correctly

### `@lru_cache` — memoization

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
from functools import lru_cache

@lru_cache(maxsize=32)
def encode_special(self, text):
    return self.enc.encode_single_token(text)
```

**Key concept:** `@lru_cache` caches return values so repeated calls with the same arguments are instant.

---

## 4. Context Managers

Context managers (`with` statements) ensure setup/cleanup code always runs, even if exceptions occur.

### Using context managers

From [`nanochat/common.py`](../nanochat/common.py):

```python
def download_file_with_lock(url, filename, postprocess_fn=None):
    file_path = os.path.join(base_dir, filename)
    lock_path = file_path + ".lock"

    with FileLock(lock_path):        # acquires lock, auto-releases when block exits
        if os.path.exists(file_path):
            return file_path

        with urllib.request.urlopen(url) as response:   # auto-closes connection
            content = response.read()

        with open(file_path, 'wb') as f:                # auto-closes file
            f.write(content)
```

### Writing your own context manager with `@contextmanager`

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
from contextlib import contextmanager

@contextmanager
def timeout(duration, formula):
    def timeout_handler(signum, frame):
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield                        # <-- control returns to the `with` block here
    signal.alarm(0)              # cleanup: cancel the alarm

# Usage:
with timeout(3, "2+2"):
    result = eval("2+2")
```

**Key concepts:**
- Code before `yield` runs on entry (setup)
- Code after `yield` runs on exit (cleanup)
- The `with` block body executes at the `yield` point

---

## 5. Comprehensions (List, Dict, Set)

Comprehensions are concise ways to build collections from iterables.

### List comprehensions

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Build a list of transformer blocks
nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)])

# Filter parameters by shape
group_params = [p for p in matrix_params if p.shape == shape]
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
# List directory, filter, and sort in one expression
parquet_files = sorted([
    f for f in os.listdir(data_dir)
    if f.endswith('.parquet') and not f.endswith('.tmp')
])
```

### Dict comprehensions

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Value embeddings for alternating layers
self.value_embeds = nn.ModuleDict({
    str(i): nn.Embedding(padded_vocab_size, kv_dim)
    for i in range(config.n_layer)
    if has_ve(i, config.n_layer)
})
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
# Convert bfloat16 tensors to float for CPU inference
model_data = {
    k: v.float() if v.dtype == torch.bfloat16 else v
    for k, v in model_data.items()
}
```

### Set comprehensions

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Get unique shapes from a list of parameters
for shape in sorted({p.shape for p in matrix_params}):
    group_params = [p for p in matrix_params if p.shape == shape]
```

**Key concept:** `{expr for x in iterable}` with curly braces creates a set (unique values only).

---

## 6. Lambda Functions

Lambdas are anonymous one-line functions, often used for short callbacks.

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
get_special = lambda s: self.tokenizer.encode_special(s)
python_start = get_special("<|python_start|>")
python_end = get_special("<|python_end|>")
```

From [`nanochat/dataset.py`](../nanochat/dataset.py):

```python
# Format shard filenames
index_to_filename = lambda index: f"shard_{index:05d}.parquet"
```

From [`nanochat/dataloader.py`](../nanochat/dataloader.py):

```python
# Find shortest document in buffer using lambda as key function
shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
# Sort by modification time
model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
```

**When to use lambdas:**
- Short, throwaway functions (especially as `key=` arguments to `sorted`/`min`/`max`)
- Simple transformations in `map()` or `filter()`
- Avoid lambdas for anything complex — use a named function instead

---

## 7. F-Strings

F-strings (formatted string literals) embed expressions directly in strings.

From [`nanochat/common.py`](../nanochat/common.py):

```python
# Simple variable interpolation
print0(f"Autodetected device type: {device_type}")

# Format specifiers for numbers
print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")

# Expressions inside braces
print0(f"Scaling the LR ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
# Zero-padded numbers
model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
# If step=42, produces "model_000042.pt"

optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
```

**Common format specifiers:**
- `:.2f` — 2 decimal places (float)
- `:.2e` — scientific notation with 2 decimal places
- `:06d` — zero-padded integer, 6 digits wide
- `:.6f` — 6 decimal places

---

## 8. Tuple Unpacking

Python lets you unpack sequences into multiple variables in one statement.

### Basic unpacking

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Unpack a tuple of tensors
cos, sin = cos_sin

# Unpack tensor dimensions
B, T, C = x.size()
B, T = idx.size()
```

From [`nanochat/common.py`](../nanochat/common.py):

```python
# Unpack function return values
ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
```

### Unpacking in loops

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
for i, (token, mask) in enumerate(zip(token_column, token_masks)):
    if not completed[i]:
        results[i].append(token)
        masks[i].append(mask)
```

From [`nanochat/optim.py`](../nanochat/optim.py):

```python
# Unpack coefficients in a loop
for a, b, c in polar_express_coeffs[:ns_steps]:
    A = X.mT @ X
    B = b * A + c * (A @ A)
    X = a * X + X @ B
```

### Star unpacking

From [`nanochat/optim.py`](../nanochat/optim.py):

```python
shape, device, dtype = p.shape, p.device, p.dtype
# Later:
state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
# *shape unpacks e.g. (768, 3072) into two separate args: (num_params, 768, 3072)
```

---

## 9. Dictionary Patterns

Dictionaries are fundamental to Python. Here are patterns used throughout the codebase.

### `dict()` constructor with keyword arguments

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
param_groups = [
    dict(kind='adamw', params=lm_head_params, lr=0.004, betas=(0.8, 0.96),
         eps=1e-10, weight_decay=0.01),
    dict(kind='muon', params=group_params, lr=0.02,
         momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
]
```

### `nn.ModuleDict` — named sub-modules

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
self.transformer = nn.ModuleDict({
    "wte": nn.Embedding(padded_vocab_size, config.n_embd),
    "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
})
```

### Dictionary mapping pattern

From [`nanochat/common.py`](../nanochat/common.py):

```python
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
model_dir = {
    "base": "base_checkpoints",
    "sft": "chatsft_checkpoints",
    "rl": "chatrl_checkpoints",
}[source]  # Immediate indexing — acts like a switch/match statement
```

### `**kwargs` — dictionary unpacking into function arguments

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
model_config_kwargs = meta_data["model_config"]
model_config = GPTConfig(**model_config_kwargs)
# Equivalent to: GPTConfig(sequence_len=2048, vocab_size=32768, ...)
```

---

## 10. Closures and Nested Functions

A closure is a function that captures variables from its enclosing scope.

### `nonlocal` keyword

From [`nanochat/dataloader.py`](../nanochat/dataloader.py):

```python
pq_idx, rg_idx, epoch = 0, 0, 1

def refill_buffer():
    nonlocal pq_idx, rg_idx, epoch          # modify outer variables
    doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
    token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
    for tokens in token_lists:
        doc_buffer.append(tokens)
```

**Key concepts:**
- `nonlocal` tells Python that `pq_idx`, `rg_idx`, and `epoch` belong to the enclosing function, not the local scope
- Without `nonlocal`, assigning to these names would create new local variables
- This pattern is useful for callbacks and helper functions that need to update shared state

### Nested helper function

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
def render_conversation(self, conversation, max_tokens=2048):
    ids, mask = [], []

    def add_tokens(token_ids, mask_val):
        """Helper that captures ids and mask from the outer scope."""
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        ids.extend(token_ids)                    # modifies outer list (no nonlocal needed for .extend)
        mask.extend([mask_val] * len(token_ids))

    add_tokens(bos, 0)
    # ...
```

**Why no `nonlocal` here?** Lists are mutable — calling `.extend()` modifies the list in place without reassigning the variable. `nonlocal` is only needed when you reassign with `=`.

---

## 11. Generators and `yield`

Generators produce values lazily, one at a time, instead of building an entire list in memory.

### Basic generator with `yield`

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
@torch.inference_mode()
def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
    """Naive autoregressive streaming inference."""
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    for _ in range(max_tokens):
        logits = self.forward(ids)
        logits = logits[:, -1, :]
        # ... sampling logic ...
        token = next_ids.item()
        yield token       # <-- produces one token at a time
```

Usage:

```python
for token in model.generate(prompt_tokens, max_tokens=64):
    print(tokenizer.decode([token]), end="", flush=True)
```

### Generator for streaming batched output

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
def generate(self, tokens, num_samples=1, max_tokens=None, ...):
    # ... setup ...
    while True:
        if max_tokens is not None and num_generated >= max_tokens:
            break
        if all(state.completed for state in row_states):
            break

        next_ids = sample_next_token(logits, rng, temperature, top_k)
        # ... process tokens ...

        yield token_column, token_masks    # yield a batch of tokens
        num_generated += 1
```

### Infinite generator for data loading

From [`nanochat/dataloader.py`](../nanochat/dataloader.py):

```python
def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """Infinite iterator over document batches from parquet files."""
    while True:  # iterate infinitely (multi-epoch)
        for pq_idx in range(len(parquet_paths)):
            # ... read row groups ...
            yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch)
        epoch += 1
```

**Key concepts:**
- `yield` pauses the function and returns a value; the function resumes when `next()` is called
- Generators are memory-efficient — they don't store all values at once
- They're ideal for streaming data (tokens, batches, files)
- A generator can run forever (`while True`) — the caller controls when to stop

---

## 12. Exception Handling

From [`nanochat/engine.py`](../nanochat/engine.py):

```python
def eval_with_timeout(formula, max_time=3):
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        signal.alarm(0)        # cleanup: cancel any pending alarm
        return None
```

From [`nanochat/dataset.py`](../nanochat/dataset.py):

```python
for attempt in range(1, max_attempts + 1):
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        # ... download file ...
        return True
    except (requests.RequestException, IOError) as e:
        print(f"Attempt {attempt}/{max_attempts} failed: {e}")
        # Clean up partial files
        for path in [filepath + ".tmp", filepath]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass
```

**Key concepts:**
- `try`/`except` catches errors without crashing the program
- `except (TypeA, TypeB) as e:` catches multiple exception types
- Bare `except:` catches everything (use sparingly — only for cleanup)
- Retry patterns: loop with `try`/`except` and exponential backoff

---

## 13. Class Methods and Alternative Constructors

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
class HuggingFaceTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, hf_path):
        tokenizer = HFTokenizer.from_pretrained(hf_path)
        return cls(tokenizer)

    @classmethod
    def from_directory(cls, tokenizer_dir):
        tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")
        tokenizer = HFTokenizer.from_file(tokenizer_path)
        return cls(tokenizer)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        tokenizer = HFTokenizer(BPE(byte_fallback=True, unk_token=None, fuse_unk=False))
        # ... configure and train ...
        tokenizer.train_from_iterator(text_iterator, trainer)
        return cls(tokenizer)
```

**Pattern:** One `__init__` that takes the core data, plus multiple `@classmethod` constructors for different creation scenarios. This is Python's idiomatic replacement for constructor overloading.

---

## 14. The `functools` Module

### `functools.partial` — pre-filling function arguments

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
from functools import partial
```

`partial` creates a new function with some arguments pre-filled:

```python
# Instead of writing:
def my_linear(x):
    return F.linear(x, weight, bias=False)

# You can write:
my_linear = partial(F.linear, bias=False)
```

### `functools.lru_cache` — memoization

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
from functools import lru_cache

@lru_cache(maxsize=32)
def encode_special(self, text):
    return self.enc.encode_single_token(text)
```

This caches the 32 most recent results. If `encode_special("<|bos|>")` is called again with the same argument, it returns the cached result instantly.

---

## 15. Assertions for Defensive Programming

Assertions catch bugs early by validating assumptions.

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Validate architecture constraints
assert self.n_embd % self.n_head == 0
assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

# Validate runtime conditions
assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices"
```

From [`nanochat/gpt.py`](../nanochat/gpt.py):

```python
# Validate string patterns
assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
```

From [`nanochat/checkpoint_manager.py`](../nanochat/checkpoint_manager.py):

```python
assert phase in ["train", "eval"], f"Invalid phase: {phase}"
```

**Best practices:**
- Use assertions for "this should never happen" conditions
- Always include a message string explaining what went wrong
- Don't use assertions for user input validation (they can be disabled with `-O`)

---

## 16. String Formatting and Constants

### Module-level constants

From [`nanochat/tokenizer.py`](../nanochat/tokenizer.py):

```python
SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]

SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ..."""
```

### ANSI color codes for terminal output

From [`nanochat/common.py`](../nanochat/common.py):

```python
class ColoredFormatter(logging.Formatter):
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'

    def format(self, record):
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"
        return super().format(record)
```

---

## 17. Type Annotations

Type annotations document expected types without enforcing them at runtime.

From [`nanochat/optim.py`](../nanochat/optim.py):

```python
from torch import Tensor

def adamw_step_fused(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient
    exp_avg: Tensor,        # (32768, 768) - first moment
    exp_avg_sq: Tensor,     # (32768, 768) - second moment
    step_t: Tensor,         # () - 0-D CPU tensor
    lr_t: Tensor,           # () - 0-D CPU tensor
    beta1_t: Tensor,        # () - 0-D CPU tensor
    beta2_t: Tensor,        # () - 0-D CPU tensor
    eps_t: Tensor,          # () - 0-D CPU tensor
    wd_t: Tensor,           # () - 0-D CPU tensor
) -> None:
    ...
```

From [`nanochat/optim.py`](../nanochat/optim.py):

```python
class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
```

From [`nanochat/common.py`](../nanochat/common.py):

```python
def is_ddp_requested() -> bool:
    return all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
```

**Key concepts:**
- `param: Type` annotates function parameters
- `-> Type` annotates the return type
- `list[dict]` means "a list of dictionaries" (Python 3.9+)
- Annotations are metadata only — Python doesn't enforce them at runtime
- They help IDEs, linters, and other developers understand your code

---

## Summary

| Concept | Where to Look | Key Takeaway |
|---------|---------------|--------------|
| Classes & Inheritance | `gpt.py` | Build hierarchy with `super().__init__()`, prefer composition |
| Dataclasses | `gpt.py` | Use `@dataclass` for config/data containers |
| Decorators | `optim.py`, `engine.py` | Wrap behavior: `@torch.compile`, `@torch.no_grad()` |
| Context Managers | `engine.py`, `common.py` | `with` for resource cleanup; `@contextmanager` for custom |
| Comprehensions | `gpt.py`, `checkpoint_manager.py` | Concise list/dict/set construction |
| Lambdas | `dataset.py`, `engine.py` | Short callbacks, especially `key=` arguments |
| F-Strings | Throughout | `f"value: {x:.2f}"` for formatted output |
| Tuple Unpacking | `gpt.py`, `optim.py` | `a, b, c = func()` and `*args` unpacking |
| Dict Patterns | `gpt.py`, `checkpoint_manager.py` | Mapping, `**kwargs` unpacking, immediate indexing |
| Closures | `dataloader.py`, `tokenizer.py` | Nested functions capturing outer variables; `nonlocal` |
| Generators | `engine.py`, `dataloader.py` | `yield` for lazy, memory-efficient iteration |
| Exception Handling | `dataset.py`, `engine.py` | `try`/`except` with retry and cleanup patterns |
| Class Methods | `tokenizer.py` | `@classmethod` for alternative constructors |
| `functools` | `tokenizer.py`, `gpt.py` | `lru_cache` for memoization, `partial` for currying |
| Assertions | `gpt.py` | Validate invariants with descriptive messages |
| Type Annotations | `optim.py`, `common.py` | Document types for clarity; not enforced at runtime |
