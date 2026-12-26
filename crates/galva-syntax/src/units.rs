//! Physical dimensions and unit-string parsing (SPEC §11, ADR 0008, ADR 0021).
//!
//! One segmentation implementation shared by everyone: the checker reads the
//! dimension, the engines read the SI scale factor — the two never disagree
//! because they come from the same parse.

/// A physical dimension: exponents over the six base dimensions, in the order
/// time, length, mass, current, temperature, angle.
/// Two quantities are compatible exactly when their dimensions are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dim(pub [i8; 6]);

impl Dim {
    pub const ZERO: Dim = Dim([0; 6]);

    pub fn compose(&self, other: &Dim, sign: i8) -> Dim {
        let mut out = [0; 6];
        for i in 0..6 {
            out[i] = self.0[i] + other.0[i] * sign;
        }
        Dim(out)
    }

    pub fn scale(&self, n: i8) -> Dim {
        let mut out = [0; 6];
        for i in 0..6 {
            out[i] = self.0[i] * n;
        }
        Dim(out)
    }

    pub fn is_dimensionless(&self) -> bool {
        self.0.iter().all(|e| *e == 0)
    }
}

/// Base and derived units as (dimension, scale-to-SI-base) pairs — indices are
/// time, length, mass, current, temperature, angle. Every unit here is its own
/// SI base except `deg`: the angle's SI unit is the radian, so degrees scale.
fn base_units() -> &'static [(&'static str, Dim, f64)] {
    &[
        ("Ohm", Dim([0, 2, 1, -2, 0, 0]), 1.0),
        ("rad", Dim([0, 0, 0, 0, 0, 1]), 1.0),
        ("deg", Dim([0, 0, 0, 0, 0, 1]), std::f64::consts::PI / 180.0),
        ("kg", Dim([0, 0, 1, 0, 0, 0]), 1.0),
        ("Hz", Dim([-1, 0, 0, 0, 0, 0]), 1.0),
        ("s", Dim([1, 0, 0, 0, 0, 0]), 1.0),
        ("m", Dim([0, 1, 0, 0, 0, 0]), 1.0),
        ("A", Dim([0, 0, 0, 1, 0, 0]), 1.0),
        ("K", Dim([0, 0, 0, 0, 1, 0]), 1.0),
        ("V", Dim([-3, 2, 1, -1, 0, 0]), 1.0),
        ("F", Dim([4, -2, -1, 2, 0, 0]), 1.0),
        ("S", Dim([3, -2, -1, 2, 0, 0]), 1.0),
        ("N", Dim([-2, 1, 1, 0, 0, 0]), 1.0),
    ]
}

fn prefix_scale(prefix: char) -> f64 {
    match prefix {
        'n' => 1e-9,
        'u' => 1e-6,
        'm' => 1e-3,
        'k' => 1e3,
        'M' => 1e6,
        'G' => 1e9,
        _ => 1.0,
    }
}

/// Parse a unit suffix multiplicatively, longest `prefix + unit` first, then
/// the longest bare unit — `mV` is millivolt, `Nm` newton·meter, `kg` atomic
/// because `g` is not a unit (SPEC §11.1). Returns the dimension and the scale
/// factor to SI base units: `ms` is time scaled `1e-3`, `deg` is angle scaled
/// `π/180`. The scale of a product is the product of the scales.
pub fn parse_unit(unit: &str) -> Option<(Dim, f64)> {
    const PREFIXES: [char; 6] = ['n', 'u', 'm', 'k', 'M', 'G'];
    if unit.is_empty() {
        return None;
    }
    let mut dim = Dim::ZERO;
    let mut scale = 1.0;
    let mut rest = unit;
    while !rest.is_empty() {
        let mut hit: Option<(Dim, f64)> = None;
        let mut len = 0;
        for prefix in PREFIXES {
            if let Some(after) = rest.strip_prefix(prefix) {
                for (name, d, s) in base_units() {
                    if after.starts_with(name) && name.len() + 1 > len {
                        hit = Some((*d, prefix_scale(prefix) * s));
                        len = name.len() + 1;
                    }
                }
            }
        }
        if hit.is_none() {
            for (name, d, s) in base_units() {
                if rest.starts_with(name) && name.len() > len {
                    hit = Some((*d, *s));
                    len = name.len();
                }
            }
        }
        let (d, s) = hit?;
        dim = dim.compose(&d, 1);
        scale *= s;
        rest = &rest[len..];
    }
    Some((dim, scale))
}
