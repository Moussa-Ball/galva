//! The fused Adam step — one kernel instead of twelve, bit-for-bit the
//! composition it replaces. The fusion discipline is the one ADR 0016 and the
//! M6 census demand: per element, the exact operations of the unfused
//! composition in the exact same order, so the result is identical bits on
//! every device — nothing is reassociated, nothing is approximated anew.
//!
//! The constants deserve their paragraph. In the unfused composition the
//! interpreter computes `1.0 - beta1` in f64 and narrows when the scalar meets
//! the tensor — and f32(1.0 - 0.9) is *not* the same bits as 1.0f32 - 0.9f32
//! (measured: 3DCCCCCD against 3DCCCCD0). The fused kernel therefore derives
//! every constant through the f64 path too, so the values entering the f32
//! arithmetic are the same bits either way. This is the kind of detail fusion
//! exists to get right, and the tests pin it against the composition itself.

use std::rc::Rc;

use crate::cuda;
use crate::{Axis, Tensor, err};

/// The step's result: updated parameter, first moment, second moment — in
/// the order std/optim.gva's adam() returns them.
pub type AdamStep = (Rc<Tensor>, Rc<Tensor>, Rc<Tensor>);

/// The hyperparameters narrowed for the kernel — derived in f64 from the
/// values the language pass, exactly as the interpreter's arithmetic produces
/// them before narrowing. std passes Adam's universal 0.9 / 0.999 / 1e-8;
/// anyone else writing the composition in plain Galva gets the same bits,
/// because the narrowing happens at the same point either way.
pub(crate) struct AdamConstants {
    pub beta1: f32,
    pub om1: f32,
    pub beta2: f32,
    pub om2: f32,
    pub eps: f32,
}

/// The narrowing discipline, exactly: hyperparameters arrive as the f64 values
/// the language computed, and every derived constant is produced in f64 before
/// narrowing — the same bits the unfused composition's scalar tensors carry,
/// because they narrow at the same point in the same way.
pub(crate) fn adam_constants(beta1: f64, beta2: f64, eps: f64) -> AdamConstants {
    AdamConstants {
        beta1: beta1 as f32,
        om1: (1.0f64 - beta1) as f32,
        beta2: beta2 as f32,
        om2: (1.0f64 - beta2) as f32,
        eps: eps as f32,
    }
}

/// One Adam step for one parameter, fused: returns (pNext, mNext, vNext) as
/// detached leaves — the update never joins the graph, exactly the contract
/// of the composition in `std/optim.gva`. Per element, the exact sequence:
///
/// ```text
/// mn  = m·beta1 + g·om1            (two multiplies, one add, in this order)
/// vn  = v·beta2 + (g·g)·om2
/// pn  = p − (mn·lrT) / (vn^0.5 + eps)
/// ```
///
/// with `vn^0.5` computed exactly as the unfused pow would be on the same
/// device: libm `powf` on the host, the lg2/ex2 hardware path on CUDA.
pub fn adam_step(
    p: &Rc<Tensor>,
    m: &Rc<Tensor>,
    v: &Rc<Tensor>,
    lr_t: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
) -> Result<AdamStep, crate::TensorError> {
    if p.axes != m.axes || p.axes != v.axes {
        return err(
            "adam needs the parameter and both moments in the same shape — moments initialize with zerosLike(p)"
                .to_string(),
        );
    }
    let grad = {
        let store = p.grad.borrow();
        store.as_ref().map(|g| Rc::new((**g).clone_leaf()))
    };
    let Some(g) = grad else {
        return err(
            "no gradient here — call `loss.backward()` before the optimizer step".to_string(),
        );
    };
    if g.axes != p.axes {
        return err("gradient shape disagrees with the parameter".to_string());
    }
    let lr32 = lr_t as f32;
    let c = adam_constants(beta1, beta2, eps);

    crate::census::tick("adam_step", p.len());
    if p.on_cuda() {
        return cuda::adam_step_cuda(p, &g, m, v, lr32, &c);
    }

    // The host kernel — the composition's arithmetic, in its exact order.
    let len = p.len();
    let mut pn = vec![0.0f32; len];
    let mut mn = vec![0.0f32; len];
    let mut vn = vec![0.0f32; len];
    let (pd, gd, md, vd) = (p.cpu(), g.cpu(), m.cpu(), v.cpu());
    for i in 0..len {
        let (p_, g_, m_, v_) = (pd[i], gd[i], md[i], vd[i]);
        let t1 = m_ * c.beta1;
        let t2 = g_ * c.om1;
        let m_next = t1 + t2;
        let u1 = v_ * c.beta2;
        let u2 = g_ * g_;
        let u3 = u2 * c.om2;
        let v_next = u1 + u3;
        let w1 = m_next * lr32;
        let w2 = v_next.powf(0.5);
        let w3 = w2 + c.eps;
        let w4 = w1 / w3;
        pn[i] = p_ - w4;
        mn[i] = m_next;
        vn[i] = v_next;
    }
    let axes: Vec<Axis> = p.axes.clone();
    let p_next = leaf(&axes, pn)?;
    let m_next = leaf(&axes, mn)?;
    let v_next = leaf(&axes, vn)?;
    Ok((p_next, m_next, v_next))
}

/// A detached leaf, placement-respecting through the one honest funnel.
fn leaf(axes: &[Axis], data: Vec<f32>) -> Result<Rc<Tensor>, crate::TensorError> {
    Tensor::from_data(axes.to_vec(), data)
}
