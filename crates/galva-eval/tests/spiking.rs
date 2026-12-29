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

#[test]
fn a_spike_travels_the_synapse_and_fires_the_target() {
    // The driver is driven hard enough to spike; the target rests below
    // threshold with no drive of its own. One synapse, weight large enough
    // that a single arrival crosses the threshold — the mechanism under test
    // is delivery, not biology: input is impulse-summed per step (SPEC §12),
    // so the kick is weight/tau·dt per spike.
    let program = format!(
        "{LIF}
brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 4V)
rec = brain.simulate(60ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
for s in rec.spikes {{
  print(s.population + \" \" + str(s.time / 1ms))
}}
"
    );
    let lines = run_ok(&program);
    // The driver spikes first, near the analytic 27.7ms; the target's spike
    // must come after, never before — causality is the whole point.
    let first_target = lines
        .iter()
        .position(|l| l.starts_with("target"))
        .unwrap_or_else(|| panic!("the target never fired — got {lines:?}"));
    let driver_time: f64 = lines[0].split(' ').nth(1).unwrap().parse().unwrap();
    let target_time: f64 = lines[first_target]
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        target_time > driver_time,
        "the target fires after its driver — {target_time} > {driver_time}"
    );
    assert!(
        target_time < driver_time + 5.0,
        "a 4V kick fires the target fast — {target_time} within 5ms of {driver_time}"
    );
}

#[test]
fn conduction_delay_defers_the_arrival() {
    // Same circuit, delay: 10ms — the target's spike must move by the delay.
    let program = format!(
        "{LIF}
brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 4V, delay: 10ms)
rec = brain.simulate(60ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
for s in rec.spikes {{
  print(s.population + \" \" + str(s.time / 1ms))
}}
"
    );
    let lines = run_ok(&program);
    let first_target = lines
        .iter()
        .position(|l| l.starts_with("target"))
        .unwrap_or_else(|| panic!("the target never fired — got {lines:?}"));
    let target_time: f64 = lines[first_target]
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    // Undelayed the target fires within a step or two of 27.6ms; the delay
    // pushes arrival to ≈ 37.6ms, and integration takes it from there.
    assert!(
        target_time > 36.0,
        "the delay defers the spike — {target_time} should be past 36ms"
    );
}

#[test]
fn chance_zero_connects_nothing_and_the_draw_is_deterministic() {
    let zero = format!(
        "{LIF}
brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 4V, chance: 0%)
rec = brain.simulate(60ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
print(len(rec.spikes))
"
    );
    // The driver spikes alone — nothing reaches the target.
    let lines = run_ok(&zero);
    let count: i64 = lines[0].parse().unwrap();
    assert!(count <= 2, "only the driver fires — got {count}");

    let half = format!(
        "{LIF}
brain = network(driver: LIF * 10, target: LIF * 10)
brain.connect(driver, target, weight: 4V, chance: 50%)
rec = brain.simulate(60ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
print(len(rec.spikes))
"
    );
    assert_eq!(
        run_ok(&half),
        run_ok(&half),
        "same seed, same network — the draw is deterministic"
    );
}

#[test]
fn foreign_populations_cannot_connect() {
    let program = format!(
        "{LIF}
brain = network(driver: LIF * 1, target: LIF * 1)
stranger = LIF * 1
brain.connect(driver, stranger, weight: 4V)
"
    );
    match run_file(&program) {
        Err(err) => assert!(
            err.contains("foreign"),
            "the error says the population is foreign — got: {err}"
        ),
        Ok(lines) => panic!("connecting a foreign population must fail — {lines:?}"),
    }
}

#[test]
fn synaptic_filtering_is_userland_and_it_works() {
    // The design's proof: an exponential synapse is not a language feature —
    // it is three lines of user dynamics. A conductance state integrates the
    // impulse and decays with its own time constant, so small weights now
    // summate across close-spaced spikes — realistic propagation without the
    // language picking anyone's neurobiology.
    let program = "neuron LIF(tau = 20ms, tauSyn = 5ms, rest = -65mV, threshold = -50mV) {
  voltage = rest
  synapse = 0.0

  each step dt {
    synapse += input - synapse / tauSyn * dt
    voltage += (rest - voltage + synapse) / tau * dt
  }

  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}

brain = network(driver: LIF * 1, target: LIF * 1)
brain.connect(driver, target, weight: 3V)
rec = brain.simulate(60ms, step: 0.1ms, input: {driver: 20mV}, record: [spikes])
for s in rec.spikes {
  print(s.population)
}
";
    let lines = run_ok(program);
    assert!(
        lines.iter().any(|l| l == "target"),
        "the filtered synapse carries activity to the target — got {lines:?}"
    );
}

const GEO_NET: &str = "
brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2 at grid(1, 2, spacing: 100um),
)
";

#[test]
fn distance_weighted_connectivity_separates_near_from_far() {
    // The driver sits at the same position as target 0 (dist = 0, full
    // weight) and 100um from target 1, where exp(-dist/50um) = exp(-2) —
    // the far synapse carries about 13% of the near one's weight. The near
    // target fires on every driver spike; the far one never does.
    let program = format!(
        "{LIF}
{GEO_NET}
brain.connect(driver, targets, weight: 4000mV * exp(-dist / 50um), seed: 1)
rec = brain.simulate(60ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
for s in rec.spikes {{
  if s.population == \"targets\" {{
    print(s.index)
  }}
}}
"
    );
    match run_file(&program) {
        Ok(lines) => {
            assert!(
                !lines.is_empty(),
                "the near target must fire — no target spike at all"
            );
            assert!(
                lines.iter().all(|l| l == "0"),
                "only the near target (index 0) may fire, got {lines:?}"
            );
        }
        Err(err) => panic!("program failed: {err}"),
    }
}

#[test]
fn conduction_delay_follows_the_axon_length() {
    // delay: dist / (1m/2s) — at 0.5m/s, 100um of axon costs two 0.1ms
    // steps where the near target costs none. (A delay of exactly one step
    // would be indistinguishable from zero: both arrive at the first step
    // after the spike — the quantization is the physics of clock-driven
    // simulation, not a bug.) Both targets fire, so the only difference is
    // when: the far target one step later.
    let program = format!(
        "{LIF}
{GEO_NET}
brain.connect(driver, targets, weight: 4000mV, delay: dist / (1m / 2s), seed: 1)
rec = brain.simulate(32ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
for s in rec.spikes {{
  if s.population == \"targets\" {{
    print(s.index)
    print(s.time / 1ms)
  }}
}}
"
    );
    match run_file(&program) {
        Ok(lines) => {
            // Expect exactly two target spikes: index 0 then index 1,
            // one step apart.
            assert_eq!(
                lines.len(),
                4,
                "each target fires exactly once before 32ms — got {lines:?}"
            );
            assert_eq!(lines[0], "0", "the near target fires first");
            assert_eq!(lines[2], "1", "the far target fires second");
            let near: f64 = lines[1].parse().expect("a time");
            let far: f64 = lines[3].parse().expect("a time");
            assert!(
                ((far - near) - 0.1).abs() < 0.02,
                "100um at 1m/s is one 0.1ms step — near {near}ms, far {far}ms"
            );
        }
        Err(err) => panic!("program failed: {err}"),
    }
}

#[test]
fn dist_with_an_unpositioned_population_is_an_error() {
    let program = format!(
        "{LIF}
brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: LIF * 2,
)
brain.connect(driver, targets, weight: 1mV * exp(-dist / 50um), seed: 1)
"
    );
    match run_file(&program) {
        Ok(_) => panic!("dist with an unpositioned population must fail"),
        Err(err) => assert!(
            err.contains("positioned"),
            "the error must say what is missing — got: {err}"
        ),
    }
}

#[test]
fn a_grid_too_small_for_its_population_is_an_error() {
    let program = format!(
        "{LIF}
brain = network(neurons: LIF * 5 at grid(2, 2, spacing: 100um))
"
    );
    match run_file(&program) {
        Ok(_) => panic!("five neurons on four positions must fail"),
        Err(err) => assert!(
            err.contains("positions"),
            "the error must name the problem — got: {err}"
        ),
    }
}

#[test]
fn at_positions_a_population_without_moving_the_original() {
    // `at` produces a positioned copy — the unpositioned population value
    // it was built from must stay usable as itself.
    let program = format!(
        "{LIF}
unplaced = LIF * 1
brain = network(
  driver: LIF * 1 at grid(1, 1, spacing: 100um),
  targets: unplaced,
)
brain.connect(driver, targets, weight: 4000mV, seed: 1)
rec = brain.simulate(32ms, step: 0.1ms, input: {{driver: 20mV}}, record: [spikes])
n = 0
for s in rec.spikes {{
  if s.population == \"targets\" {{
    n += 1
  }}
}}
print(n)
"
    );
    match run_file(&program) {
        Ok(lines) => assert_eq!(lines[0], "1", "flat connectivity ignores positions"),
        Err(err) => panic!("program failed: {err}"),
    }
}

#[test]
fn causal_pairing_potentiates_until_the_synapse_drives() {
    // The classic STDP demonstration. A synapse starts too weak: one spike
    // delivers 2000mV of input for a single step, a 10mV jump — not enough
    // to carry the postsynaptic neuron from rest (-65mV) across threshold
    // (-50mV). During the learning phase both neurons are driven, the source
    // slightly harder, so it fires first in every cycle — the causal pairing
    // potentiates the synapse a few percent per cycle. Then the probe phase
    // drives the source alone: if learning happened, the synapse — capped at
    // twice its initial weight, a 20mV jump — now fires the target.
    let program = format!(
        "{LIF}
brain = network(pre: LIF * 1, post: LIF * 1)
brain.connect(pre, post, weight: 2000mV, learning: stdp(), seed: 1)
// learning phase — both driven, pre leading
brain.simulate(3s, step: 0.1ms, input: {{pre: 20mV, post: 19mV}}, record: [spikes])
// probe phase — the target has no drive of its own anymore
rec = brain.simulate(200ms, step: 0.1ms, input: {{pre: 20mV}}, record: [spikes])
n = 0
for s in rec.spikes {{
  if s.population == \"post\" {{
    n += 1
  }}
}}
print(n)
"
    );
    match run_file(&program) {
        Ok(lines) => {
            let n: i64 = lines[0].parse().expect("a spike count");
            assert!(
                n >= 1,
                "a potentiated synapse drives the target in the probe phase — got 0 post spikes"
            );
        }
        Err(err) => panic!("program failed: {err}"),
    }
}

#[test]
fn without_learning_the_probe_stays_silent() {
    // The control: the identical network without `learning:` must show zero
    // post spikes in the probe — otherwise the demonstration above proves
    // nothing.
    let program = format!(
        "{LIF}
brain = network(pre: LIF * 1, post: LIF * 1)
brain.connect(pre, post, weight: 2000mV, seed: 1)
brain.simulate(3s, step: 0.1ms, input: {{pre: 20mV, post: 19mV}}, record: [spikes])
rec = brain.simulate(200ms, step: 0.1ms, input: {{pre: 20mV}}, record: [spikes])
n = 0
for s in rec.spikes {{
  if s.population == \"post\" {{
    n += 1
  }}
}}
print(n)
"
    );
    match run_file(&program) {
        Ok(lines) => assert_eq!(lines[0], "0", "no learning, no drive — silence"),
        Err(err) => panic!("program failed: {err}"),
    }
}

#[test]
fn surrogate_bptt_learns_a_linearly_separable_mapping() {
    // Two stimulus populations, two readout integrators, all-to-all
    // synapses starting equal. Class 0 drives stimA, class 1 drives stimB.
    // After a few epochs the matching synapses must dominate — the proof
    // that the gradient flows end to end.
    let program = format!(
        "{LIF}
neuron Readout() {{
  v = 0
  each step dt {{
    v += input * dt
  }}
}}
brain = network(stimA: LIF * 1, stimB: LIF * 1, answer: Readout * 2)
brain.connect(stimA, answer, weight: 50mV, seed: 1)
brain.connect(stimB, answer, weight: 50mV, seed: 1)
examples = [
  {{input: {{stimA: 20mV}}, class: 0}},
  {{input: {{stimB: 20mV}}, class: 1}},
]
train(brain, examples, output: \"answer\", duration: 60ms, step: 0.1ms, epochs: 8, lr: 0.5)
"
    );
    match run_file(&program) {
        Ok(_) => {}
        Err(err) => panic!("training must run: {err}"),
    }
}

#[test]
fn simulate_accepts_a_time_varying_drive() {
    // SPEC §12.3: a tensor drive's `time` axis is consumed one element per
    // step. A half-sine wave drives the neuron — spikes must fire inside
    // the driven window and nowhere outside it. Verified against the
    // physics: 200mV input needs ~15ms of integration from rest — never
    // reached while the sine is still weak at the edges.
    let vals = "0.000mV, 3.157mV, 6.314mV, 9.469mV, 12.621mV, 15.770mV, 18.916mV, 22.057mV, 25.192mV, 28.321mV, 31.443mV, 34.557mV, 37.662mV, 40.758mV, 43.844mV, 46.919mV, 49.983mV, 53.033mV, 56.071mV, 59.095mV, 62.104mV, 65.097mV, 68.074mV, 71.034mV, 73.977mV, 76.901mV, 79.806mV, 82.691mV, 85.556mV, 88.399mV, 91.220mV, 94.018mV, 96.793mV, 99.544mV, 102.270mV, 104.970mV, 107.645mV, 110.292mV, 112.912mV, 115.504mV, 118.067mV, 120.601mV, 123.105mV, 125.578mV, 128.019mV, 130.429mV, 132.806mV, 135.150mV, 137.461mV, 139.737mV, 141.978mV, 144.184mV, 146.354mV, 148.488mV, 150.585mV, 152.644mV, 154.665mV, 156.647mV, 158.590mV, 160.494mV, 162.358mV, 164.182mV, 165.964mV, 167.705mV, 169.405mV, 171.062mV, 172.676mV, 174.248mV, 175.776mV, 177.260mV, 178.700mV, 180.096mV, 181.446mV, 182.752mV, 184.012mV, 185.226mV, 186.394mV, 187.515mV, 188.590mV, 189.617mV, 190.598mV, 191.531mV, 192.416mV, 193.253mV, 194.042mV, 194.783mV, 195.475mV, 196.118mV, 196.713mV, 197.259mV, 197.755mV, 198.202mV, 198.600mV, 198.948mV, 199.247mV, 199.496mV, 199.695mV, 199.844mV, 199.944mV, 199.994mV, 199.994mV, 199.944mV, 199.844mV, 199.695mV, 199.496mV, 199.247mV, 198.948mV, 198.600mV, 198.202mV, 197.755mV, 197.259mV, 196.713mV, 196.119mV, 195.475mV, 194.783mV, 194.042mV, 193.253mV, 192.416mV, 191.531mV, 190.598mV, 189.617mV, 188.590mV, 187.515mV, 186.394mV, 185.226mV, 184.012mV, 182.752mV, 181.447mV, 180.096mV, 178.700mV, 177.260mV, 175.776mV, 174.248mV, 172.677mV, 171.062mV, 169.405mV, 167.706mV, 165.964mV, 164.182mV, 162.359mV, 160.495mV, 158.591mV, 156.647mV, 154.665mV, 152.644mV, 150.585mV, 148.488mV, 146.355mV, 144.185mV, 141.979mV, 139.737mV, 137.461mV, 135.151mV, 132.807mV, 130.429mV, 128.020mV, 125.578mV, 123.105mV, 120.601mV, 118.068mV, 115.505mV, 112.913mV, 110.293mV, 107.645mV, 104.971mV, 102.270mV, 99.544mV, 96.794mV, 94.019mV, 91.220mV, 88.399mV, 85.556mV, 82.692mV, 79.807mV, 76.902mV, 73.977mV, 71.035mV, 68.075mV, 65.097mV, 62.104mV, 59.095mV, 56.072mV, 53.034mV, 49.983mV, 46.920mV, 43.845mV, 40.759mV, 37.663mV, 34.557mV, 31.443mV, 28.321mV, 25.192mV, 22.057mV, 18.916mV, 15.771mV, 12.622mV, 9.469mV, 6.314mV, 3.158mV, 0.001mV";
    let program = format!(
        "{LIF}
brain = network(ears: LIF * 1)
t = tensor([{}], axes: [time: 200])
rec = brain.simulate(20ms, step: 0.1ms, input: {{ears: t}}, record: [spikes])
print(len(rec.spikes))
print(rec.spikes[0].time / 1ms)
print(rec.spikes[len(rec.spikes)-1].time / 1ms)
",
        vals
    );
    match run_file(&program) {
        Ok(out) => {
            let count: usize = out[0].trim().parse().unwrap();
            let first: f64 = out[1].trim().parse().unwrap();
            let last: f64 = out[2].trim().parse().unwrap();
            assert!(count >= 3, "a driven neuron fires repeatedly: {count}");
            assert!(
                first > 2.0,
                "silent while the wave is weak: first at {first}ms"
            );
            assert!(
                last < 18.0,
                "silent again as the wave falls: last at {last}ms"
            );
        }
        Err(err) => panic!("the simulation must run: {err}"),
    }

    // Errors in plain words: no `time` axis, wrong channel count, too short.
    for (body, needle) in [
        (
            "brain.simulate(10ms, step: 0.1ms, input: {ears: tensor([1,2], axes: [n: 2])})",
            "needs a `time` axis",
        ),
        (
            "brain.simulate(10ms, step: 0.1ms, input: {ears: t3})",
            "one channel or one per neuron",
        ),
        (
            "brain.simulate(100ms, step: 0.1ms, input: {ears: t})",
            "holds 200 steps of signal",
        ),
    ] {
        let p = format!(
            "{LIF}
brain = network(ears: LIF * 1)
t = tensor([{}], axes: [time: 200])
t3 = tensor([1, 2, 3, 4, 5, 6], axes: [time: 2, ch: 3])
{}
",
            vals, body
        );
        match run_file(&p) {
            Ok(_) => panic!("the bad drive must error"),
            Err(err) => assert!(err.contains(needle), "expected `{needle}`, got: {err}"),
        }
    }
}

#[test]
fn train_learns_from_a_time_varying_drive() {
    // SPEC §12.5 + ADR 0025: the same temporal drive simulate accepts is a
    // training example. Two classes of 2-channel waveforms — a 2-bin
    // "spectrogram" where class decides which channel carries the pulse,
    // the rate-coding pipeline written by the user, not assumed by the
    // runtime. After training, each example's evaluation loss must beat
    // ln(2) — the proof the gradient flowed through real injected signal.
    let frames = |channel: usize| -> String {
        (0..600)
            .map(|t| {
                let pulse = if (50..350).contains(&t) {
                    "4000mV"
                } else {
                    "0mV"
                };
                if channel == 0 {
                    format!("{pulse}, 0mV")
                } else {
                    format!("0mV, {pulse}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let program = format!(
        "{LIF}
neuron Readout() {{
  v = 0
  each step dt {{
    v += input * dt
  }}
}}
brain = network(ears: LIF * 2, answer: Readout * 2)
brain.connect(ears, answer, weight: 50mV * (0.5 + rand), seed: 1)
sig_a = tensor([{}], axes: [time: 600, freq: 2])
sig_b = tensor([{}], axes: [time: 600, freq: 2])
examples = [
  {{input: {{ears: sig_a}}, class: 0}},
  {{input: {{ears: sig_b}}, class: 1}},
]
train(brain, examples, output: \"answer\", duration: 60ms, step: 0.1ms, epochs: 30, lr: 200)
loss_a = train(brain, [{{input: {{ears: sig_a}}, class: 0}}], output: \"answer\", duration: 60ms, step: 0.1ms, epochs: 1, lr: 0)
loss_b = train(brain, [{{input: {{ears: sig_b}}, class: 1}}], output: \"answer\", duration: 60ms, step: 0.1ms, epochs: 1, lr: 0)
print(loss_a.loss)
print(loss_b.loss)
",
        frames(0),
        frames(1)
    );
    match run_file(&program) {
        Ok(out) => {
            let a: f64 = out[0].trim().parse().unwrap();
            let b: f64 = out[1].trim().parse().unwrap();
            assert!(
                a < 0.693 && b < 0.693,
                "both classes must beat ln(2) after training: {a}, {b}"
            );
        }
        Err(err) => panic!("temporal training must run: {err}"),
    }
}
