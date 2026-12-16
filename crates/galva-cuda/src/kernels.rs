//! The PTX kernel inventory — hand-written, targeted at `sm_75` (the dev GTX 1650)
//! and upward-compatible through the driver JIT. Slice 1 carries exactly one kernel:
//! the smallest real proof that the whole pipeline — write PTX, load through the
//! driver, launch, read back — works end to end. The inventory grows per op slice,
//! never ahead of measurement.

/// Fill a device buffer of f32 with one value.
/// Parameters: (pointer u64, value f32, count u32).
pub const FILL_F32: &str = r"
.version 8.0
.target sm_75
.address_size 64

.visible .entry fill_f32(
    .param .u64 fill_f32_param_0,
    .param .f32 fill_f32_param_1,
    .param .u32 fill_f32_param_2
)
{
    .reg .u32 %r<5>;
    .reg .u64 %rd<3>;
    .reg .f32 %f1;
    .reg .pred %p1;

    ld.param.u64 %rd1, [fill_f32_param_0];
    ld.param.f32 %f1, [fill_f32_param_1];
    ld.param.u32 %r2, [fill_f32_param_2];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r3, %r4;

    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;

    mad.wide.u32 %rd2, %r1, 4, %rd1;
    st.global.f32 [%rd2], %f1;

DONE:
    ret;
}
";
