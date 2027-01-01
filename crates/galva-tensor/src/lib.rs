//! Named-axis tensors and reverse-mode automatic differentiation.
//!
//! The design is the heart of Galva: every axis carries the name of the variable
//! that decides its size. Operations match axes **by name, never by position** —
//! so a whole class of shape bugs cannot exist, and the rest are caught by name
//! comparison with messages a human understands.
//!
//! Layout is row-major in axis order. Implementations are straightforward CPU loops:
//! correctness first, honest speed later — the whole point of the milestones ahead.

// Index arithmetic here is inherently strided; explicit indices read truer.
#![allow(clippy::needless_range_loop)]

pub mod adam;
pub mod backward;
mod census;
pub(crate) mod cuda;
pub(crate) mod cuda_norm;
pub(crate) mod cuda_scan;
pub mod data;
pub mod ops;
pub mod placement;
pub mod watch;

pub use ops::*;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

pub use backward::backward;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// One dimension of a tensor: a name and a size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    pub name: String,
    pub size: usize,
}

impl Axis {
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Axis {
            name: name.into(),
            size,
        }
    }
}

/// Error type for tensor operations — the interpreter renders these as diagnostics.
#[derive(Debug, Clone)]
pub struct TensorError(pub String);

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

pub(crate) type Result<T> = std::result::Result<T, TensorError>;

pub(crate) fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(TensorError(message.into()))
}

/// How a tensor was produced — the node of the autodiff graph.
#[derive(Debug, Clone)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<Rc<Tensor>>,
    /// Where in the user's program this tensor was born — recorded only while
    /// watch is on (ADR 0018): the backward pass reads it to report a
    /// non-finite gradient against the forward line that caused it.
    pub site: Option<watch::Site>,
    /// The layer running when this tensor was born — the statistical
    /// sentinels are evaluated at the step boundary, outside the layer's
    /// execution context, so the provenance travels with the node.
    pub layer: Option<std::rc::Rc<str>>,
}

/// Operations that record backward rules. Constructors and data movement
/// (`flat`, `rename`) are operations too — backward must undo them.
#[derive(Debug, Clone)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    /// Element-wise comparisons — 1.0 where true, 0.0 where false. Like
    /// argmax they are choices: no gradient flows through them.
    CmpLt,
    CmpLtEq,
    CmpGt,
    CmpGtEq,
    CmpEq,
    CmpNotEq,
    PowConst(f32),
    PowBase(f32),
    Exp,
    Log,
    Sqrt,
    Abs,
    Tanh,
    Sin,
    Cos,
    Relu,
    Sigmoid,
    /// Contraction over the named axes (one or several).
    Contract {
        over: Vec<String>,
    },
    Sum {
        over: Vec<String>,
    },
    Mean {
        over: Vec<String>,
    },
    Softmax {
        over: String,
    },
    /// Fused softmax + cross-entropy against integer targets; axes: [.., classes].
    CrossEntropy {
        classes: String,
    },
    /// Merge consecutive-in-spirit axes into one (`flat`).
    Flat {
        from: Vec<String>,
        into: String,
    },
    Rename {
        renames: Vec<(String, String)>,
    },
    /// Reorder/expand to a target axis list (`arrange`) — the transposition primitive.
    Arrange {
        axes: Vec<Axis>,
    },
    /// Rows picked by integer indices along one axis (embeddings, batching).
    Gather {
        over: String,
    },
    /// One axis split into several, data untouched (`split`).
    Split {
        axis: String,
        into: Vec<Axis>,
    },
    /// The position of the maximum along an axis — no gradient (a choice).
    Argmax {
        over: String,
    },
    /// A contiguous slice along one axis (`narrow`).
    Narrow {
        over: String,
        start: usize,
        len: usize,
    },
    Concat {
        over: String,
        left: usize,
    },
    /// Sliding contraction (ADR 0010): the kernel window axes share the names
    /// of the spatial axes they travel. `slide` pairs each spatial axis name
    /// with its window size; `over` is the contracted channel axis.
    Conv {
        over: String,
        stride: usize,
        dilation: usize,
        pads: Vec<(usize, usize)>,
    },
    /// Nearest-neighbour repetition along one axis (ADR 0026): every position
    /// of `over` repeated `factor` times — the decoder half of the codec spine.
    Upsample {
        over: String,
        factor: usize,
    },
    /// Sliding-window power spectrum contracted into triangular mel filters
    /// (ADR 0027): differentiable end to end, the reconstruction loss surface
    /// of the codec literature.
    MelSpectrogram {
        window: usize,
        hop: usize,
        bands: usize,
        rate: f64,
    },
    Scalar,
}

/// Where a tensor's numbers live — ADR 0017: device residency is the only
/// design that wins. CPU tensors are plain vectors, exactly as before; CUDA
/// tensors own a device allocation whose host access goes through exactly one
/// transfer function, so every PCIe crossing in the engine greps to one place.
#[derive(Debug)]
pub enum Storage {
    Cpu(Vec<f32>),
    Cuda(std::rc::Rc<galva_cuda::CudaBuffer>),
}

impl Storage {
    /// Byte length of the payload (f32 counts × 4).
    pub fn bytes(&self) -> usize {
        match self {
            Storage::Cpu(v) => v.len() * 4,
            Storage::Cuda(b) => b.bytes(),
        }
    }
}

/// A dense f32 tensor with named axes.
#[derive(Debug)]
pub struct Tensor {
    pub id: u64,
    pub axes: Vec<Axis>,
    pub storage: Storage,
    /// Gradient written by [`backward`] for leaf tensors. Interior mutability is
    /// contained here: it is written exactly once per backward pass.
    pub grad: RefCell<Option<Box<Tensor>>>,
    /// How this tensor was produced; `None` for leaves (parameters, data).
    pub node: Option<Node>,
}

fn element_count(axes: &[Axis]) -> Result<usize> {
    axes.iter().try_fold(1usize, |acc, axis| acc.checked_mul(axis.size)).ok_or_else(|| {
        let shape = axes
            .iter()
            .map(|a| format!("{} {}", a.name, a.size))
            .collect::<Vec<_>>()
            .join(" × ");
        TensorError(format!(
            "the shape {shape} describes more values than this machine can count — its element count overflows usize"
        ))
    })
}

fn host_alloc_error(values: usize) -> TensorError {
    let bytes = values.saturating_mul(4);
    let mib = bytes as f64 / (1024.0 * 1024.0);
    TensorError(format!(
        "a tensor of {values} values ({mib:.1} MiB) does not fit in host memory — memory allocation failed"
    ))
}

fn host_vec(values: usize) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(values)
        .map_err(|_| host_alloc_error(values))?;
    Ok(data)
}

impl Tensor {
    // ---- constructors ----

    pub(crate) fn raw(axes: Vec<Axis>, data: Vec<f32>) -> Result<Rc<Tensor>> {
        debug_assert_eq!(
            data.len(),
            element_count(&axes).unwrap_or(usize::MAX),
            "data length must match the axes"
        );
        // Watch scans leaves too: a NaN can enter the program through the
        // data itself, and "the corpus carried it" is a root cause exactly
        // like "exp overflowed". Constant fills are scanned once as data —
        // the pass costs what the allocation already cost.
        if watch::enabled() {
            watch::scan_produced(watch::scan_detect(&data), "constructor", &[])?;
        }
        // Creation lands where placement says — the one funnel every
        // constructor pours through, so `--device cuda` needs exactly this
        // one honest upload site and nothing else. Allocation failure is a
        // typed error: silent CPU fallback would make placement lie.
        if let Some(device) = placement::creation_device()? {
            let values = data.len();
            let buf = crate::cuda::alloc_f32(&device, values)?;
            if values > 0 {
                // SAFETY: f32 is plain old data and the slice covers exactly the
                // vector's initialized bytes for the duration of the copy. The
                // device copy only reads those bytes before returning.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, values * 4) };
                buf.copy_from_host(bytes).map_err(|e| {
                    TensorError(format!("copying a tensor to the GPU failed — {e}"))
                })?;
            }
            return Ok(Rc::new(Tensor {
                id: next_id(),
                axes,
                storage: Storage::Cuda(std::rc::Rc::new(buf)),
                grad: RefCell::new(None),
                node: None,
            }));
        }
        Ok(Rc::new(Tensor {
            id: next_id(),
            axes,
            storage: Storage::Cpu(data),
            grad: RefCell::new(None),
            node: None,
        }))
    }

    /// A device-resident tensor from an existing CUDA allocation — crate-internal:
    /// callers are op implementations moving canonical buffers, never user code.
    /// No graph node: intermediates are not the operation, the final produced_cuda is.
    pub(crate) fn raw_cuda(axes: Vec<Axis>, buf: galva_cuda::CudaBuffer) -> Rc<Tensor> {
        Rc::new(Tensor {
            id: next_id(),
            axes,
            storage: Storage::Cuda(std::rc::Rc::new(buf)),
            grad: RefCell::new(None),
            node: None,
        })
    }

    /// A device tensor sharing an existing allocation — sound because tensor
    /// data is immutable after construction, so shared ownership can never
    /// observe a mutation. `split_axis` is the honest user: the data does not
    /// move, only the shape's meaning changes.
    /// The nodeless shared constructor — backward internals relabel without
    /// creating tape. Sharing stays sound for the same reason: immutability.
    pub(crate) fn raw_cuda_shared_plain(
        axes: Vec<Axis>,
        buf: std::rc::Rc<galva_cuda::CudaBuffer>,
    ) -> Rc<Tensor> {
        Rc::new(Tensor {
            id: next_id(),
            axes,
            storage: Storage::Cuda(buf),
            grad: RefCell::new(None),
            node: None,
        })
    }

    pub(crate) fn raw_cuda_shared(
        op: Op,
        inputs: Vec<Rc<Tensor>>,
        axes: Vec<Axis>,
        buf: std::rc::Rc<galva_cuda::CudaBuffer>,
    ) -> Rc<Tensor> {
        let node = if in_backward() {
            None
        } else {
            Some(Node {
                op,
                inputs,
                site: watch::current_site(),
                layer: watch::current_layer(),
            })
        };
        Rc::new(Tensor {
            id: next_id(),
            axes,
            storage: Storage::Cuda(buf),
            grad: RefCell::new(None),
            node,
        })
    }

    /// A constant leaf tensor. CUDA placement allocates and fills on-device:
    /// a large `zeros` must fail against the GPU's real memory, not after
    /// materializing a pointless copy in host memory first.
    fn constant(axes: Vec<Axis>, value: f32) -> Result<Rc<Tensor>> {
        let len = element_count(&axes)?;
        if let Some(device) = placement::creation_device()? {
            let buf = crate::cuda::alloc_f32(&device, len)?;
            buf.fill_u32(value.to_bits())
                .map_err(|e| TensorError(format!("filling a tensor on the GPU failed — {e}")))?;
            return Ok(Tensor::raw_cuda(axes, buf));
        }
        let mut data = host_vec(len)?;
        data.resize(len, value);
        Tensor::raw(axes, data)
    }

    /// A leaf tensor of zeros.
    pub fn zeros(axes: Vec<Axis>) -> Result<Rc<Tensor>> {
        Tensor::constant(axes, 0.0)
    }

    /// A leaf tensor of ones.
    pub fn ones(axes: Vec<Axis>) -> Result<Rc<Tensor>> {
        Tensor::constant(axes, 1.0)
    }

    /// A leaf tensor filled with a constant.
    pub fn full(axes: Vec<Axis>, value: f32) -> Result<Rc<Tensor>> {
        Tensor::constant(axes, value)
    }

    /// A leaf tensor of normally distributed random values (mean 0, variance 1),
    /// from a reproducible seed — reproducibility is a design promise.
    pub fn randn(axes: Vec<Axis>, seed: u64) -> Result<Rc<Tensor>> {
        let len = element_count(&axes)?;
        let mut rng = SmallRng::new(seed);
        let mut data = host_vec(len)?;
        for _ in 0..len {
            data.push(rng.normal());
        }
        Tensor::raw(axes, data)
    }

    /// A rank-0 tensor holding one number — how scalars meet tensors.
    pub fn scalar(value: f32) -> Result<Rc<Tensor>> {
        Tensor::raw(Vec::new(), vec![value])
    }

    // ---- storage access (ADR 0017) ----

    /// The CPU payload as a slice. Kernels call this only after dispatching on
    /// storage: reaching it with a device-resident tensor is a dispatch bug in
    /// the engine itself, which is what the panic names — never user input.
    pub fn cpu(&self) -> &[f32] {
        match &self.storage {
            Storage::Cpu(v) => v,
            Storage::Cuda(_) => panic!(
                "cpu() reached with a CUDA-resident tensor — the op dispatch above                  failed to route by storage; this is an engine bug, not user input"
            ),
        }
    }

    /// The tensor's numbers on the host, wherever they live — **the** transfer
    /// point of the engine. CPU tensors clone; CUDA tensors cross the bus here
    /// and nowhere else. Printing, indexing and data export go through this.
    pub fn host_copy(&self) -> Result<Vec<f32>> {
        match &self.storage {
            Storage::Cpu(v) => Ok(v.clone()),
            Storage::Cuda(buf) => {
                // A natural synchronization point: the device-side watch scan
                // drains here, before poisoned numbers could be read as fine.
                if watch::enabled() {
                    cuda_scan::drain()?;
                }
                let bytes = buf.copy_to_host().map_err(|e| {
                    TensorError(format!("reading a tensor back from the GPU failed — {e}"))
                })?;
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect())
            }
        }
    }

    /// True when the tensor's numbers live on a CUDA device.
    pub fn on_cuda(&self) -> bool {
        matches!(self.storage, Storage::Cuda(_))
    }
}

/// The explicit host-to-device boundary (ADR 0017): a fresh leaf on the GPU
/// holding the same numbers. Movement is a hard edge of the autodiff graph by
/// design — data crossing devices is data entering the program, exactly like
/// reading a corpus. Constructors creating tensors directly on-device arrive
/// with the device-placement slice; this is the honest movement primitive.
pub fn to_cuda(tensor: &Rc<Tensor>, device: &galva_cuda::CudaDevice) -> Result<Rc<Tensor>> {
    // Already resident: nothing to do — a single-device machine today, so
    // CUDA-resident means resident here. Creators funnel through placement
    // and would otherwise pay a down-and-up roundtrip for nothing.
    if tensor.on_cuda() {
        return Ok(tensor.clone());
    }
    let data = tensor.host_copy()?;
    let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
    let buf = crate::cuda::alloc_f32(device, data.len())?;
    if !bytes.is_empty() {
        buf.copy_from_host(&bytes)
            .map_err(|e| TensorError(format!("copying a tensor to the GPU failed — {e}")))?;
    }
    Ok(Rc::new(Tensor {
        id: next_id(),
        axes: tensor.axes.clone(),
        storage: Storage::Cuda(std::rc::Rc::new(buf)),
        grad: RefCell::new(None),
        node: None,
    }))
}

impl Tensor {
    /// A leaf tensor from explicit data (row-major in axis order).
    pub fn from_data(axes: Vec<Axis>, data: Vec<f32>) -> Result<Rc<Tensor>> {
        for (i, axis) in axes.iter().enumerate() {
            if axes[..i].iter().any(|a| a.name == axis.name) {
                return err(format!(
                    "two axes cannot share the name `{}` — names are meaning. If they are different dimensions, give the second its own name (like dimOut) and rename after contraction",
                    axis.name
                ));
            }
        }
        let expect = element_count(&axes)?;
        if data.len() != expect {
            return err(format!(
                "the axes describe {} values but {} were given",
                expect,
                data.len()
            ));
        }
        Tensor::raw(axes, data)
    }

    // ---- inspection ----

    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// The logical element count — a shape property, never a data read:
    /// correct on every device by construction.
    pub fn len(&self) -> usize {
        self.axes.iter().map(|a| a.size).product::<usize>().max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.axes.iter().any(|a| a.size == 0)
    }

    pub fn axis(&self, name: &str) -> Option<&Axis> {
        self.axes.iter().find(|a| a.name == name)
    }

    pub fn axis_index(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|a| a.name == name)
    }

    pub fn shape_words(&self) -> String {
        if self.axes.is_empty() {
            return "scalar".to_string();
        }
        self.axes
            .iter()
            .map(|a| format!("{} {}", a.name, a.size))
            .collect::<Vec<_>>()
            .join(" × ")
    }

    /// Row-major strides: stride[i] is the linear distance of one step in axis i.
    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1usize; self.axes.len()];
        for i in (0..self.axes.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.axes[i + 1].size;
        }
        strides
    }

    // ---- metadata operations ----

    /// Rename axes. Names are meaning: renaming is how you say the meaning changed.
    /// A leaf copy without history: the same values, no tape. On device the
    /// buffer is shared — the data is immutable, so copying it would be pure
    /// waste — on the host the copy is a copy, exactly as detach always was.
    pub fn detach_leaf(self: &Rc<Tensor>) -> Result<Rc<Tensor>> {
        let storage = match &self.storage {
            Storage::Cuda(buf) => Storage::Cuda(buf.clone()),
            Storage::Cpu(data) => Storage::Cpu(data.clone()),
        };
        Ok(Rc::new(Tensor {
            id: next_id(),
            axes: self.axes.clone(),
            storage,
            grad: RefCell::new(None),
            node: None,
        }))
    }

    /// New axes over the same data, no tape — the batching reshape and its
    /// kin. Callers owe the same-length invariant; it is checked, because
    /// silent shape lies are how placements corrupt.
    pub fn relabel_leaf(self: &Rc<Tensor>, axes: Vec<Axis>) -> Result<Rc<Tensor>> {
        let expect: usize = axes.iter().map(|a| a.size).product();
        if expect != self.len() {
            return err(format!(
                "relabeling disagrees with the data — {} values but the new axes describe {}",
                self.len(),
                expect
            ));
        }
        let storage = match &self.storage {
            Storage::Cuda(buf) => Storage::Cuda(buf.clone()),
            Storage::Cpu(data) => Storage::Cpu(data.clone()),
        };
        Ok(Rc::new(Tensor {
            id: next_id(),
            axes,
            storage,
            grad: RefCell::new(None),
            node: None,
        }))
    }

    pub fn rename(self: &Rc<Tensor>, renames: &[(String, String)]) -> Result<Rc<Tensor>> {
        let mut axes = self.axes.clone();
        for (from, to) in renames {
            let Some(index) = self.axis_index(from) else {
                return err(format!(
                    "cannot rename `{from}` — this tensor has axes: {}",
                    self.names()
                ));
            };
            axes[index].name = to.clone();
        }
        // Rename is metadata-only: on device the buffer is shared outright
        // (immutable data, sound by the same argument as split), on the host
        // it copies as it always has — either way no bus is crossed silently.
        let storage = match &self.storage {
            Storage::Cuda(buf) => Storage::Cuda(buf.clone()),
            Storage::Cpu(data) => Storage::Cpu(data.clone()),
        };
        Ok(Rc::new(Tensor {
            id: next_id(),
            axes,
            storage,
            grad: RefCell::new(None),
            node: Some(Node {
                op: Op::Rename {
                    renames: renames.to_vec(),
                },
                inputs: vec![self.clone()],
                site: watch::current_site(),
                layer: watch::current_layer(),
            }),
        }))
    }

    /// Merge several axes into one, in row-major order (`[batch, rows, cols]`
    /// flattened `rows,cols → pixels` keeps batch and collapses the image).
    pub fn flat(self: &Rc<Tensor>, from: &[String], into: &str) -> Result<Rc<Tensor>> {
        for name in from {
            if self.axis(name).is_none() {
                return err(format!(
                    "cannot flatten `{name}` — this tensor has axes: {}",
                    self.names()
                ));
            }
        }
        if from.len() < 2 {
            return err("flat merges several axes into one — give at least two");
        }
        // Reorder so the flattened axes are adjacent at the end, preserving the
        // relative order of everything.
        let rest: Vec<Axis> = self
            .axes
            .iter()
            .filter(|a| !from.contains(&a.name))
            .cloned()
            .collect();
        let picked: Vec<Axis> = self
            .axes
            .iter()
            .filter(|a| from.contains(&a.name))
            .cloned()
            .collect();
        let mut arranged = rest.clone();
        arranged.extend(picked.iter().cloned());
        let moved = arrange(self, &arranged)?;
        let size: usize = picked.iter().map(|a| a.size).product();
        let mut axes = rest;
        axes.push(Axis::new(into, size));
        // Same story as rename: the reshape itself is metadata — the data
        // stays exactly where arrange left it.
        let storage = match &moved.storage {
            Storage::Cuda(buf) => Storage::Cuda(buf.clone()),
            Storage::Cpu(data) => Storage::Cpu(data.clone()),
        };
        Ok(Rc::new(Tensor {
            id: next_id(),
            axes,
            storage,
            grad: RefCell::new(None),
            node: Some(Node {
                op: Op::Flat {
                    from: from.to_vec(),
                    into: into.to_string(),
                },
                inputs: vec![self.clone()],
                site: watch::current_site(),
                layer: watch::current_layer(),
            }),
        }))
    }

    fn names(&self) -> String {
        self.axes
            .iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

// Backward is first-order: the arithmetic that computes gradients is never
// itself differentiated. While a backward walk is running, produced() and
// arrange() skip building graph nodes entirely — millions of node
// allocations (a Vec of inputs, Rc clones, op payloads) that existed only to
// be dropped, never materialized. Values are unaffected bit-for-bit; only
// the graph bookkeeping disappears.
thread_local! {
    static IN_BACKWARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn in_backward() -> bool {
    IN_BACKWARD.with(|c| c.get())
}

pub(crate) struct BackwardGuard {
    prev: bool,
}

pub(crate) fn enter_backward() -> BackwardGuard {
    let prev = IN_BACKWARD.with(|c| c.replace(true));
    BackwardGuard { prev }
}

impl Drop for BackwardGuard {
    fn drop(&mut self) {
        IN_BACKWARD.with(|c| c.set(self.prev));
    }
}

/// Build a tensor produced by an operation: data, axes, and the graph node.
pub(crate) fn produced(
    op: Op,
    inputs: Vec<Rc<Tensor>>,
    axes: Vec<Axis>,
    data: Vec<f32>,
) -> Result<Rc<Tensor>> {
    census::tick(op.name(), data.len());
    // Watch scans what arithmetic produced. Data-movement ops (arrange,
    // narrow, concat…) only permute or copy values that were scanned at
    // their own birth — they cannot create a non-finite value, so scanning
    // them again would be pure cost.
    if watch::enabled() && !op.moves_data_only() {
        watch::scan_produced(watch::scan_detect(&data), op.name(), &inputs)?;
    }
    let node = if in_backward() {
        None
    } else {
        Some(Node {
            op,
            inputs,
            site: watch::current_site(),
            layer: watch::current_layer(),
        })
    };
    Ok(Rc::new(Tensor {
        id: next_id(),
        axes,
        storage: Storage::Cpu(data),
        grad: RefCell::new(None),
        node,
    }))
}

/// The CUDA-resident twin of [`produced`]: same node semantics, same census —
/// the autodiff graph does not care where numbers live, only what they mean.
/// The fused-scan twin of produced(): the op counted non-finite values in
/// its own write loop (ADR 0018 — the scan is fused into production, as the
/// SPEC prices it). The happy path never re-reads the data; a nonzero count
/// happens once per run, so classifying it then costs nothing anyone feels.
pub(crate) fn produced_fused(
    op: Op,
    inputs: Vec<Rc<Tensor>>,
    axes: Vec<Axis>,
    data: Vec<f32>,
    nonfinite: usize,
) -> Result<Rc<Tensor>> {
    census::tick(op.name(), data.len());
    if watch::enabled() && nonfinite > 0 {
        // Rescan to classify — this is the error path, not the hot path.
        watch::scan_produced(watch::scan_slice(&data), op.name(), &inputs)?;
    }
    let node = if in_backward() {
        None
    } else {
        Some(Node {
            op,
            inputs,
            site: watch::current_site(),
            layer: watch::current_layer(),
        })
    };
    Ok(Rc::new(Tensor {
        id: next_id(),
        axes,
        storage: Storage::Cpu(data),
        grad: RefCell::new(None),
        node,
    }))
}

/// How a produced CUDA tensor is scanned for watch: `Scan` launches the
/// standalone reduction kernel behind the producer; `Fused` means the
/// producer counted non-finite values in its own write loop already — the
/// elementwise watch variants of ADR 0018 slice 5 phase 2 — and only the
/// bookkeeping happened, before the launch.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum CudaScan {
    Scan,
    Fused,
}

pub(crate) fn produced_cuda(
    op: Op,
    inputs: Vec<Rc<Tensor>>,
    axes: Vec<Axis>,
    buf: galva_cuda::CudaBuffer,
    scan: CudaScan,
) -> Result<Rc<Tensor>> {
    census::tick(op.name(), buf.bytes() / 4);
    // The device-side scan of ADR 0018 slice 5: a reduction kernel counts
    // non-finite values into the arena, launched behind the producer on the
    // same stream — no copy, no sync, detection at the step's natural
    // synchronization points. Deferred in time, never in identity.
    if scan == CudaScan::Scan && watch::enabled() && !op.moves_data_only() {
        cuda_scan::record(&buf, buf.bytes() / 4, op.name(), &inputs)?;
    }
    let node = if in_backward() {
        None
    } else {
        Some(Node {
            op,
            inputs,
            site: watch::current_site(),
            layer: watch::current_layer(),
        })
    };
    Ok(Rc::new(Tensor {
        id: next_id(),
        axes,
        storage: Storage::Cuda(std::rc::Rc::new(buf)),
        grad: RefCell::new(None),
        node,
    }))
}

impl Op {
    /// Stable lowercase name for census reporting.
    /// True when the op only permutes, copies or selects values that were
    /// scanned at their own birth — it cannot create a non-finite value from
    /// finite inputs, so watch skips scanning its output. Arithmetic and
    /// reductions return false: they are exactly where non-finite values
    /// are born.
    pub(crate) fn moves_data_only(&self) -> bool {
        matches!(
            self,
            Op::Flat { .. }
                | Op::Rename { .. }
                | Op::Arrange { .. }
                | Op::Gather { .. }
                | Op::Split { .. }
                | Op::Argmax { .. }
                | Op::Narrow { .. }
                | Op::Concat { .. }
                | Op::Upsample { .. }
                | Op::Scalar
        )
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Op::CmpLt => "cmp_lt",
            Op::CmpLtEq => "cmp_lt_eq",
            Op::CmpGt => "cmp_gt",
            Op::CmpGtEq => "cmp_gt_eq",
            Op::CmpEq => "cmp_eq",
            Op::CmpNotEq => "cmp_not_eq",
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
            Op::Neg => "neg",
            Op::PowConst(_) => "pow_const",
            Op::Exp => "exp",
            Op::Log => "log",
            Op::Sqrt => "sqrt",
            Op::Abs => "abs",
            Op::PowBase(_) => "powBase",
            Op::Tanh => "tanh",
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Relu => "relu",
            Op::Sigmoid => "sigmoid",
            Op::Contract { .. } => "contract",
            Op::Sum { .. } => "sum",
            Op::Mean { .. } => "mean",
            Op::Softmax { .. } => "softmax",
            Op::CrossEntropy { .. } => "cross_entropy",
            Op::Flat { .. } => "flat",
            Op::Rename { .. } => "rename",
            Op::Arrange { .. } => "arrange",
            Op::Split { .. } => "split",
            Op::Gather { .. } => "gather",
            Op::Argmax { .. } => "argmax",
            Op::Narrow { .. } => "narrow",
            Op::Concat { .. } => "concat",
            Op::Conv { .. } => "conv",
            Op::Upsample { .. } => "upsample",
            Op::MelSpectrogram { .. } => "melSpectrogram",
            Op::Scalar => "scalar",
        }
    }
}

fn copy_identity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GALVA_COPY_IDENTITY").is_ok())
}

/// Reorder axes (and expand new ones of size 1) to the requested arrangement —
/// the transposition primitive every other movement op is built on.
pub fn arrange(tensor: &Rc<Tensor>, axes: &[Axis]) -> Result<Rc<Tensor>> {
    for axis in axes {
        if let Some(existing) = tensor.axis(&axis.name)
            && existing.size != axis.size
            && axis.size != 1
            && existing.size != 1
        {
            return err(format!(
                "axis `{}` has size {}, not {}",
                axis.name, existing.size, axis.size
            ));
        }
    }
    // Fast path — same axes in the same order: arranging changes nothing at
    // all, so the operation is the identity function. Return the tensor
    // itself: no copy, no allocation, no graph node. The backward of the
    // identity is the identity, so gradients are bit-for-bit unaffected —
    // this is the first fusion rule: never materialize a no-op.
    // GALVA_COPY_IDENTITY=1 restores the copying behaviour — an A/B probe
    // kept because the zero-copy version measured SLOWER once and the
    // mechanism is not yet understood (see benches/README.md).
    let out_len: usize = axes.iter().map(|a| a.size).product();
    if axes == tensor.axes.as_slice() {
        if !copy_identity() {
            return Ok(tensor.clone());
        }
        census::tick("arrange", out_len);
        return Ok(Rc::new(Tensor {
            id: next_id(),
            axes: axes.to_vec(),
            storage: Storage::Cpu(tensor.cpu().to_vec()),
            grad: RefCell::new(None),
            node: Some(Node {
                op: Op::Arrange {
                    axes: axes.to_vec(),
                },
                inputs: vec![tensor.clone()],
                site: watch::current_site(),
                layer: watch::current_layer(),
            }),
        }));
    }
    let _t = crate::census::time_op("t_arrange", 0);
    // Residency decides who moves the data (ADR 0017) — the identity fast path
    // above is storage-agnostic already; the copy has a device twin.
    if tensor.on_cuda() {
        return cuda::arrange_cuda(tensor, axes);
    }
    // Map each output position back to the input. Every stride and position
    // is resolved once; the walk itself is incremental carries, like binary.
    let in_strides = tensor.strides();
    let mut step = vec![0usize; axes.len()];
    for (pos, axis) in axes.iter().enumerate() {
        if let Some(in_pos) = tensor.axis_index(&axis.name)
            && tensor.axes[in_pos].size != 1
        {
            step[pos] = in_strides[in_pos];
        }
    }
    let mut data = vec![0.0f32; out_len];
    let mut in_index = 0usize;
    let mut coords = vec![0usize; axes.len()];
    for flat_index in 0..out_len {
        data[flat_index] = tensor.cpu()[in_index];
        for pos in (0..axes.len()).rev() {
            coords[pos] += 1;
            in_index += step[pos];
            if coords[pos] < axes[pos].size {
                break;
            }
            coords[pos] = 0;
            in_index -= step[pos] * axes[pos].size;
        }
    }
    census::tick("arrange", out_len);
    let node = if in_backward() {
        None
    } else {
        Some(Node {
            op: Op::Arrange {
                axes: axes.to_vec(),
            },
            inputs: vec![tensor.clone()],
            site: watch::current_site(),
            layer: watch::current_layer(),
        })
    };
    Ok(Rc::new(Tensor {
        id: next_id(),
        axes: axes.to_vec(),
        storage: Storage::Cpu(data),
        grad: RefCell::new(None),
        node,
    }))
}

pub(crate) fn strides_of(axes: &[Axis]) -> Vec<usize> {
    let mut strides = vec![1usize; axes.len()];
    for i in (0..axes.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * axes[i + 1].size;
    }
    strides
}

/// A tiny deterministic RNG (xorshift + Box–Muller). Reproducible by seed —
/// training runs must be replayable, that is a design promise of Galva.
pub struct SmallRng(u64);

impl SmallRng {
    pub fn new(seed: u64) -> Self {
        SmallRng(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

// The storage abstraction is honest only if both variants are exercised.
// CPU semantics are proven by the whole suite above; CUDA residency is proven
// here, skipping cleanly where no device exists (AGENTS.md §6).
#[cfg(test)]
mod storage_tests {
    use super::*;

    #[test]
    fn cpu_tensors_expose_their_payload_as_a_slice() {
        // The CPU accessor is CPU behavior — pin it in words: with `auto` the
        // measured default, unmarked creation lands on the GPU of this machine.
        crate::placement::select_cpu();
        let t = Tensor::from_data(vec![Axis::new("n", 2)], vec![1.0, 2.0]).unwrap();
        assert_eq!(t.cpu(), &[1.0, 2.0]);
        assert!(!t.on_cuda());
        assert_eq!(t.host_copy().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn cuda_storage_round_trips_through_the_one_transfer_point() {
        if !galva_cuda::is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
        let device = galva_cuda::CudaDevice::open(0).expect("device opens");
        let values = vec![1.5f32, -2.5, 3.25, 42.0];
        let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
        let buf = device.alloc(bytes.len()).expect("allocation");
        buf.copy_from_host(&bytes).expect("copy in");
        let t = Tensor {
            id: next_id(),
            axes: vec![Axis::new("n", 4)],
            storage: Storage::Cuda(std::rc::Rc::new(buf)),
            grad: RefCell::new(None),
            node: None,
        };
        assert!(t.on_cuda());
        assert_eq!(
            t.host_copy().expect("the one transfer point reads back"),
            values,
            "CUDA-resident numbers cross the bus exactly, bit for bit"
        );
    }

    #[test]
    #[should_panic(expected = "engine bug")]
    fn cpu_accessor_refuses_cuda_residency_in_plain_words() {
        if !galva_cuda::is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
        let device = galva_cuda::CudaDevice::open(0).expect("device opens");
        let buf = device.alloc(4).expect("allocation");
        let t = Tensor {
            id: next_id(),
            axes: vec![Axis::new("n", 1)],
            storage: Storage::Cuda(std::rc::Rc::new(buf)),
            grad: RefCell::new(None),
            node: None,
        };
        let _ = t.cpu();
    }
}
