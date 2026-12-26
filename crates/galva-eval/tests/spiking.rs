//! Spiking neural networks (SPEC §12, ADR 0022): the correctness oracle for
//! brain-inspired computation. The LIF voltage trace and frequency-current
//! curve are analytically known — the simulation is verified against physics,
//! not against itself.

use galva_eval::Interpreter;
use galva_syntax::parser::parse_str;

fn run_file(source: &str) -> Result<Vec<String>, String> {
    let parsed = parse_str(source);
    if parsed.diagnostics.has_errors() {
        return Err(format!(
            "parse errors: {:?}",
            parsed
                .diagnostics
                .items
                .iter()
                .map(|d| d.headline())
                .collect::<Vec<_>>()
        ));
    }
    let path = std::env::temp_dir().join("galva-spiking-test.gva");
    std::fs::write(&path, source).expect("the temp file writes");
    let mut interp = Interpreter::new();
    match interp.run_file(&parsed.program, &path) {
        Ok(()) => Ok(interp.output),
        Err(err) => Err(err.message),
    }
}

/// The canonical LIF neuron of SPEC §12, as every test in this file writes it.
const LIF: &str = "neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest

  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}
";

#[test]
fn a_lone_lif_integrates_and_fires_at_the_analytic_rate() {
    // Physics: steady state V_ss = rest + input = -45mV, above threshold.
    // The voltage relaxes exponentially from rest toward V_ss and crosses
    // -50mV after tau·ln(4) ≈ 27.73ms — the first spike. After each spike the
    // 2ms refractory freezes the voltage at rest, then integration resumes:
    // the analytic spike times are 27.7, 57.5 and 87.2ms — exactly three in
    // a 100ms window. Euler at 0.1ms is close enough that the count and the
    // times to a millisecond are robust.
    let program = format!(
        "{LIF}
brain = network(neurons: LIF * 1)
rec = brain.simulate(100ms, step: 0.1ms, input: {{neurons: 20mV}}, record: [spikes])
print(len(rec.spikes))
for s in rec.spikes {{
  print(s.time / 1ms)
}}
"
    );
    match run_file(&program) {
        Ok(lines) => {
            assert_eq!(lines[0], "3", "the analytic spike count — got {lines:?}");
            for (line, expected) in lines[1..].iter().zip([27.7, 57.5, 87.2]) {
                let t: f64 = line.parse().expect("a spike time in milliseconds");
                assert!(
                    (t - expected).abs() < 1.5,
                    "spike at {t}ms, physics says {expected}ms (±1.5ms of Euler slack)"
                );
            }
        }
        Err(err) => panic!("program failed: {err}"),
    }
}

fn run_ok(source: &str) -> Vec<String> {
    match run_file(source) {
        Ok(lines) => lines,
        Err(err) => panic!("program failed: {err}"),
    }
}

fn spike_count(program: &str) -> i64 {
    run_ok(program)[0].parse().expect("a spike count")
}

fn lif_program(extra: &str) -> String {
    format!(
        "{LIF}
brain = network(neurons: LIF * 1)
rec = brain.simulate(100ms, step: 0.1ms, input: {{neurons: {extra}}}, record: [spikes])
print(len(rec.spikes))
"
    )
}

#[test]
fn below_threshold_input_never_fires() {
    // V_ss = rest + input = -55mV < threshold -50mV — the voltage asymptotes
    // below the threshold forever. Physics says zero spikes, not fewer.
    assert_eq!(spike_count(&lif_program("10mV")), 0);
}

#[test]
fn stronger_input_fires_faster() {
    // The frequency-current curve is monotone: 30mV of drive must spike
    // strictly more often than 20mV in the same window.
    let slow = spike_count(&lif_program("20mV"));
    let fast = spike_count(&lif_program("30mV"));
    assert!(
        fast > slow,
        "the f-I curve is monotone — {fast} should exceed {slow}"
    );
}

#[test]
fn a_population_steps_each_neuron_independently() {
    // Two identical neurons under identical drive spike identically — twice
    // the count of one, and the indices in the records prove both fired.
    let program = format!(
        "{LIF}
brain = network(neurons: LIF * 2)
rec = brain.simulate(100ms, step: 0.1ms, input: {{neurons: 20mV}}, record: [spikes])
print(len(rec.spikes))
print(rec.spikes[0].index)
print(rec.spikes[1].index)
"
    );
    let lines = run_ok(&program);
    assert_eq!(lines[0], "6", "two neurons, twice three spikes");
    assert_eq!(lines[1], "0");
    assert_eq!(lines[2], "1");
}

#[test]
fn parameter_overrides_make_a_faster_neuron() {
    // tau halves — integration is twice as fast, the count grows.
    let program = format!(
        "{LIF}
brain = network(neurons: LIF(tau: 10ms) * 1)
rec = brain.simulate(100ms, step: 0.1ms, input: {{neurons: 20mV}}, record: [spikes])
print(len(rec.spikes))
"
    );
    let fast = spike_count(&program);
    assert!(
        fast > 3,
        "tau = 10ms integrates twice as fast — {fast} should exceed 3"
    );
}

#[test]
fn spike_and_pause_outside_a_simulation_are_honest_errors() {
    match run_file("spike()\n") {
        Err(err) => assert!(
            err.contains("no simulation"),
            "the error names the missing simulation — got: {err}"
        ),
        Ok(lines) => panic!("spike() outside a simulation must fail, printed {lines:?}"),
    }
}
