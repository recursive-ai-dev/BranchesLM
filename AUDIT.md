# Production Audit Report: BranchesLM v0.2.1

## 1. Missing causal mask in `CoDAGQAL` attention causes temporal data leakage
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 398-399)
- **The specific problem**: The attention layer computes `scores = torch.matmul(Q, K.transpose(-2, -1))` and immediately applies `softmax`, without applying a lower-triangular causal mask.
- **Why it matters**: For an autoregressive Language Model (`TensegrityLM`), unmasked bidirectional attention allows tokens to "see" future tokens during training. The model trivially learns to copy the next token from the future, artificially driving training loss to near zero while completely destroying its ability to generate text at inference time.
- **The proposed fix**: Apply a lower-triangular mask to the scores before the softmax operation:
  ```python
  mask = torch.tril(torch.ones(seq_len, seq_len, device=scores.device)).view(1, 1, seq_len, seq_len)
  scores = scores.masked_fill(mask == 0, float('-inf'))
  probs = torch.softmax(scores, dim=-1)
  ```
- **Overlap**: No overlap.

## 2. Accumulating GPU memory leak in MEMITEngine `edit_fact`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 521-532)
- **The specific problem**: `residual` and `k_transformed` are computed outside the `with torch.no_grad():` block. Then `delta_W` is calculated. Even though `self.W += delta_W` is inside `no_grad`, appending `delta_W` as part of a `FactRecord` to `self.facts` (which persists) keeps the entire computation graph for `W` and the inputs alive in memory.
- **Why it matters**: Over successive fact edits or training steps, this creates a severe memory leak. The computation graph history of `W` builds up indefinitely in the `self.facts` list, eventually causing an Out Of Memory (OOM) crash on the GPU.
- **The proposed fix**: Detach the tensors before storing them, or compute them inside the `no_grad` block if gradients aren't needed:
  ```python
  with torch.no_grad():
      residual = v - torch.matmul(self.W, k)
      A = self.C + self.lambda_reg * torch.eye(self.d_in, device=self.C.device)
      k_transformed = torch.linalg.solve(A, k)
      delta_W = torch.outer(residual, k_transformed)
      self.W += delta_W
      self.C += torch.outer(k, k)
  ```
- **Overlap**: No overlap.

## 3. Fake training loop convergence in `SelfTrainingLoop`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (line 916)
- **The specific problem**: The `SelfTrainingLoop.train` method computes the forward pass and loss, but then performs a hardcoded pseudo-gradient update: `self.model.gamma -= self.lr * 0.01`. It never actually updates the model weights (`W1`, `W2`, `W3`) using true gradients.
- **Why it matters**: This is a correctness failure; the training loop provides the illusion of convergence by monotonically shrinking the layer norm scale `gamma` independent of the data, completely failing to optimize the model's actual parameters.
- **The proposed fix**: Remove this pseudo-training loop entirely, or implement proper backpropagation for the NumPy model by computing and applying gradients to `self.model.swiglu.W1`, `W2`, and `W3`.
- **Overlap**: No overlap.

## 4. Type crash in `SequentialReasoner.forward` when `num_steps=0`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (line 705)
- **The specific problem**: The `outputs` variable is initialized as an empty list (`[]`). If the model is instantiated with `num_steps=0`, the internal loop is skipped, and `outputs` remains an empty list. The function then directly returns `self.reasoning_proj(outputs)`.
- **Why it matters**: Passing a native Python list into a PyTorch `nn.Linear` projection (`self.reasoning_proj`) will instantly crash the forward pass with a `TypeError`.
- **The proposed fix**: Initialize `outputs` to `x` instead of an empty list, allowing it to act safely as an identity pass-through before the projection:
  ```python
  outputs = x
  for _ in range(self.num_steps):
      # ...
  ```
- **Overlap**: No overlap.

## 5. Empty batch crash risk in DataLoader iterators
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 853, 874)
- **The specific problem**: The trainer loop wraps `next(data_iter)` in a `try...except StopIteration` to cycle the dataset, but if the `loader` itself is completely empty (e.g., 0 samples due to misconfiguration), the inner `next(data_iter)` on the newly created iterator will immediately raise `StopIteration` again, which is uncaught.
- **Why it matters**: This causes the training loop to crash abruptly with an unhandled Python built-in exception during data loading, which obscures the true source of the error and fails to degrade gracefully.
- **The proposed fix**: Check for an empty dataset before the loop, or catch the inner `StopIteration` and raise a descriptive error:
  ```python
  try:
      x, y = next(data_iter)
  except StopIteration:
      data_iter = iter(loader)
      try:
          x, y = next(data_iter)
      except StopIteration:
          raise RuntimeError("DataLoader is empty")
  ```
- **Overlap**: No overlap.

## 6. Shape mismatch crash in `SimplicialNN` when `n=0`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 605-606)
- **The specific problem**: `SimplicialNN.forward` early-exits with `return h` if there are no simplices (`n == 0`).
- **Why it matters**: `h` has the shape `(batch, seq, d_features)`. However, the expected output dimension of this module is `(batch, seq, d_hidden)`. If `d_features != d_hidden`, returning `h` unmodified will cause a tensor shape mismatch exception downstream when the next layer expects `d_hidden`.
- **The proposed fix**: Project `h` to the correct hidden dimension before returning when `n == 0`:
  ```python
  if n == 0:
      return torch.relu(torch.matmul(h, self.W_skip))
  ```
- **Overlap**: No overlap.

## 7. Batch norm computed instead of per-vector norm in `DataContract`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (line 244)
- **The specific problem**: When checking the `unit_norm` invariant, `DataContract.validate` uses `norm = np.linalg.norm(val)`.
- **Why it matters**: If `val` is a batched tensor (e.g., shape `[batch_size, dim]`), this computes the Frobenius norm of the entire batch rather than the norm of each vector. This means a batch of perfectly normalized vectors will fail the `unit_norm` assertion, crashing valid executions.
- **The proposed fix**: Calculate the norm along the last axis and ensure all vectors in the batch pass the check:
  ```python
  norm = np.linalg.norm(val, axis=-1)
  BUS.assertion(self.name, np.all(np.isclose(norm, 1.0, atol=1e-6)), f"Value {spec.name} is not unit norm")
  ```
- **Overlap**: No overlap.

## 8. Silent gradient detachment bug via in-place mutation of `torch.eye`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 167-172)
- **The specific problem**: `UnitCircleRotationalDynamics.so4_rotation_matrix` initializes `Ri = torch.eye(4, ...)` which is a non-leaf tensor with `requires_grad=False`. It then mutates `Ri` in-place (`Ri[i, i], Ri[i, j] = c, -s`). `c` and `s` are derived from the learnable `theta` Parameter.
- **Why it matters**: In PyTorch, in-place modification of a tensor that doesn't natively require gradients with values that *do* require gradients will silently detach the graph in certain older setups, or trigger leaf variable errors. Backpropagation through the rotational layer is prone to failing to compute gradients for `theta` correctly.
- **The proposed fix**: Construct the rotation matrix without in-place mutation by creating a fresh tensor using `torch.stack` or by cloning `torch.eye` and setting gradients properly: `Ri = torch.eye(4, ..., device=device).clone(); Ri[i, i] = c ...`
- **Overlap**: No overlap.

## 9. Incorrect default initialization in sparse matrix buffers (DCSR/DCSC)
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 265, 301)
- **The specific problem**: In `DCSR` and `DCSC`, when initialized without a `dense` tensor (`dense=None`), `self.row_ptr` (or `self.col_ptr`) defaults to `torch.zeros(1, dtype=torch.long)`.
- **Why it matters**: In standard CSR formats, `row_ptr` must be initialized as an array of length `nrows + 1` (similarly for `ncols` in DCSC), even when empty, so that downstream sparse operations/conversions compatibility like `matvec` function correctly instead of causing out-of-bounds index errors.
- **The proposed fix**: Change the default buffer initialization to match the required dimensions. For `DCSR`:
  ```python
  self.register_buffer('row_ptr', torch.zeros(nrows + 1, dtype=torch.long))
  ```
  And similarly for `col_ptr` in `DCSC` (use `ncols + 1`).
- **Overlap**: No overlap.

## 10. Unhandled Exception Scope Leaks in `DiagnosticBus.enter_scope`
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 844, 911, 950)
- **The specific problem**: Several functions (`TensegrityTrainer.train`, `SelfTrainingLoop.train`, `TrainableAIEngine.run_full_verification`) call `BUS.enter_scope()` but do not wrap the function body in a `try...finally` block that guarantees `BUS.exit_scope()` is called.
- **Why it matters**: If an exception or a `VerificationError` occurs within the scope (e.g., during mini-batch generation or forward pass), the scope is never exited. The thread-local `depth` counter remains permanently incremented, causing all subsequent logs in that thread to be incorrectly indented and permanently breaking the visual hierarchy of the logs.
- **The proposed fix**: Wrap the logic between `enter_scope` and `exit_scope` in a `try...finally` block to ensure `exit_scope` always executes.
- **Overlap**: No overlap.

## 11. `DiagnosticBus` thread-locality drops logs from other threads
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 64-131)
- **The specific problem**: `DiagnosticBus._state` relies entirely on `threading.local()` for all state tracking, including the log `entries`. When `get_log()` or `get_stats()` is called, it only accesses the `entries` list of the thread that called it.
- **Why it matters**: In concurrent environments (e.g., multi-threaded data loading or async verification), diagnostic events emitted by worker threads are completely invisible to the main thread's audit logs. This silently drops telemetry data and defeats the purpose of a centralized logging bus.
- **The proposed fix**: Store the `entries` list globally (e.g., using `cls._entries = []` with a `threading.Lock()` inside `emit` to ensure thread-safe appends), while keeping `depth` inside `threading.local()` to preserve scope indentations per-thread.
- **Overlap**: No overlap.

## 12. Ruff E701/E702 Compliance (One-line compound statements)
- **File(s) and line numbers affected**: `branches_lm_v0_2_1.py` (lines 535, 539, 580, 799, 988)
- **The specific problem**: Several control flow structures (`if`, `for`) are written as one-line compound statements with inline bodies (e.g., `for block in self.blocks: h = block(h)`).
- **Why it matters**: This directly violates the Ruff E701/E702 style constraints established in the repository's rules. It breaks automated linters and formatting tools, which is a measurable inefficiency in CI/CD pipelines.
- **The proposed fix**: Expand the inline statements into standard multi-line blocks. For example, change line 799 to:
  ```python
  for block in self.blocks:
      h = block(h)
  ```
- **Overlap**: No overlap.
