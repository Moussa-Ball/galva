//! Dimensions come from the shared implementation in `galva-syntax` (SPEC §11,
//! ADR 0008, ADR 0021) — one segmentation for checker and engines. Only the
//! diagnostic formatting, which nothing but the checker needs, lives here.

pub(crate) use galva_syntax::units::Dim;

pub(crate) fn parse_unit(unit: &str) -> Option<Dim> {
    galva_syntax::units::parse_unit(unit).map(|(dim, _)| dim)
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
