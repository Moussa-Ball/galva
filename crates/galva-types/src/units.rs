//! Physical dimensions and unit-string parsing (SPEC §11.1, ADR 0008).

/// A physical dimension: exponents over the six base dimensions, in the order
/// time, length, mass, current, temperature, angle.
/// Two quantities are compatible exactly when their dimensions are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dim(pub(crate) [i8; 6]);

impl Dim {
    pub(crate) const ZERO: Dim = Dim([0; 6]);

    pub(crate) fn compose(&self, other: &Dim, sign: i8) -> Dim {
        let mut out = [0; 6];
        for i in 0..6 {
            out[i] = self.0[i] + other.0[i] * sign;
        }
        Dim(out)
    }

    pub(crate) fn scale(&self, n: i8) -> Dim {
        let mut out = [0; 6];
        for i in 0..6 {
            out[i] = self.0[i] * n;
        }
        Dim(out)
    }

    pub(crate) fn is_dimensionless(&self) -> bool {
        self.0.iter().all(|e| *e == 0)
    }
}

/// Base and derived units as dimension vectors — indices are time, length,
/// mass, current, temperature, angle.
fn base_units() -> &'static [(&'static str, Dim)] {
    &[
        ("Ohm", Dim([0, 2, 1, -2, 0, 0])),
        ("rad", Dim([0, 0, 0, 0, 0, 1])),
        ("deg", Dim([0, 0, 0, 0, 0, 1])),
        ("kg", Dim([0, 0, 1, 0, 0, 0])),
        ("Hz", Dim([-1, 0, 0, 0, 0, 0])),
        ("s", Dim([1, 0, 0, 0, 0, 0])),
        ("m", Dim([0, 1, 0, 0, 0, 0])),
        ("A", Dim([0, 0, 0, 1, 0, 0])),
        ("K", Dim([0, 0, 0, 0, 1, 0])),
        ("V", Dim([-3, 2, 1, -1, 0, 0])),
        ("F", Dim([4, -2, -1, 2, 0, 0])),
        ("S", Dim([3, -2, -1, 2, 0, 0])),
        ("N", Dim([-2, 1, 1, 0, 0, 0])),
    ]
}

/// Parse a unit suffix multiplicatively, longest `prefix + unit` first, then
/// the longest bare unit — `mV` is millivolt, `Nm` newton·meter, `kg` atomic
/// because `g` is not a unit (SPEC §11.1). Prefixes scale values, never
/// dimensions, so they only guide the segmentation.
pub(crate) fn parse_unit(unit: &str) -> Option<Dim> {
    const PREFIXES: [char; 6] = ['n', 'u', 'm', 'k', 'M', 'G'];
    if unit.is_empty() {
        return None;
    }
    let mut dim = Dim::ZERO;
    let mut rest = unit;
    while !rest.is_empty() {
        let mut hit: Option<Dim> = None;
        let mut len = 0;
        for prefix in PREFIXES {
            if let Some(after) = rest.strip_prefix(prefix) {
                for (name, d) in base_units() {
                    if after.starts_with(name) && name.len() + 1 > len {
                        hit = Some(*d);
                        len = name.len() + 1;
                    }
                }
            }
        }
        if hit.is_none() {
            for (name, d) in base_units() {
                if rest.starts_with(name) && name.len() > len {
                    hit = Some(*d);
                    len = name.len();
                }
            }
        }
        hit?;
        dim = dim.compose(&hit?, 1);
        rest = &rest[len..];
    }
    Some(dim)
}

/// A dimension in words, for diagnostics: an exact known unit when there is
/// one (`ms` is "time", `mV` "voltage"), a greedy derived decomposition when
/// it helps (`V/s`), else the base-dimension form.
pub(crate) fn format_dim(dim: &Dim) -> String {
    const NAMES: [(&str, Dim, &str); 13] = [
        ("s", Dim([1, 0, 0, 0, 0, 0]), "time"),
        ("m", Dim([0, 1, 0, 0, 0, 0]), "length"),
        ("kg", Dim([0, 0, 1, 0, 0, 0]), "mass"),
        ("A", Dim([0, 0, 0, 1, 0, 0]), "current"),
        ("K", Dim([0, 0, 0, 0, 1, 0]), "temperature"),
        ("rad", Dim([0, 0, 0, 0, 0, 1]), "angle"),
        ("Hz", Dim([-1, 0, 0, 0, 0, 0]), "frequency"),
        ("N", Dim([-2, 1, 1, 0, 0, 0]), "force"),
        ("V", Dim([-3, 2, 1, -1, 0, 0]), "voltage"),
        ("Ohm", Dim([0, 2, 1, -2, 0, 0]), "resistance"),
        ("F", Dim([4, -2, -1, 2, 0, 0]), "capacitance"),
        ("S", Dim([3, -2, -1, 2, 0, 0]), "conductance"),
        ("", Dim([0, 0, 0, 0, 0, 0]), "dimensionless"),
    ];
    for (_, d, name) in NAMES {
        if d == *dim {
            return name.to_string();
        }
    }
    let derived: [(&str, Dim); 5] = [
        ("V", Dim([-3, 2, 1, -1, 0, 0])),
        ("Ohm", Dim([0, 2, 1, -2, 0, 0])),
        ("F", Dim([4, -2, -1, 2, 0, 0])),
        ("S", Dim([3, -2, -1, 2, 0, 0])),
        ("N", Dim([-2, 1, 1, 0, 0, 0])),
    ];
    let base: [(&str, usize); 6] = [
        ("s", 0),
        ("m", 1),
        ("kg", 2),
        ("A", 3),
        ("K", 4),
        ("rad", 5),
    ];
    let mut remaining = *dim;
    let mut num: Vec<String> = Vec::new();
    let mut den: Vec<String> = Vec::new();
    let push = |sym: &str, n: i8, num: &mut Vec<String>, den: &mut Vec<String>| {
        let piece = if n.abs() == 1 {
            sym.to_string()
        } else {
            format!("{sym}^{}", n.abs())
        };
        if n > 0 {
            num.push(piece)
        } else {
            den.push(piece)
        }
    };
    for (sym, d) in derived {
        loop {
            let reduced = remaining.compose(&d, -1);
            let gain: i8 = remaining.0.iter().map(|e| e.abs()).sum::<i8>()
                - reduced.0.iter().map(|e| e.abs()).sum::<i8>();
            let fits = (0..6).all(|i| {
                remaining.0[i] == 0
                    || d.0[i] == 0
                    || (remaining.0[i] > 0) == (d.0[i] > 0) && remaining.0[i].abs() >= d.0[i].abs()
            });
            if fits && gain > 0 {
                push(sym, 1, &mut num, &mut den);
                remaining = reduced;
            } else {
                break;
            }
        }
    }
    for (sym, idx) in base {
        let e = remaining.0[idx];
        if e != 0 {
            push(sym, e, &mut num, &mut den);
        }
    }
    let numerator = if num.is_empty() {
        "1".to_string()
    } else {
        num.join("·")
    };
    if den.is_empty() {
        numerator
    } else {
        format!("{numerator}/{}", den.join("·"))
    }
}
