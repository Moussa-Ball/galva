# Audio codecs — the research study

Ordered by Moussa, January 2027, before any codec work in Galva. The question:
**what does it take to build an extremely memory-light, faithful, robust codec —
and what must the language provide so that a user can build one, including
architectures that do not exist yet?**

Sources are the primary papers: Opus (RFC 6716), SoundStream (Zeghidour et al.
2021), EnCodec (Défossez et al. 2022), DAC/Improved RVQGAN (Kumar et al. 2023),
FSQ (Mentzer et al. 2024), WavTokenizer (2024), SNAC (2024), LPCNet (Valin &
Skoglund 2019), StreamLSC / ECC-style entropy-constrained codecs (2025–2026).

---

## 1. The two families — and why the neural one wins the future

**Classical codecs** (Opus, the best ever made by hand) are pipelines of
hand-designed DSP: linear prediction (SILK) for speech, an MDCT filterbank
with band-energy coding (CELT) for music, switched per frame, with a
hand-built psychoacoustic bit allocation and an arithmetic coder at the end.
Opus spans 6 kb/s speech to transparent stereo — but every piece is fixed by
its authors. Nothing in it is learned, and its quality ceiling at very low
bitrate is hard: below ~6 kb/s the speech model itself is the bottleneck.

**Neural codecs** replace the whole pipeline with a trained
encoder → quantizer → decoder, and they crush the classical floor: intelligible
speech at 1–3 kb/s, credible music at 6–8 kb/s. Every advance since 2021 has
come from this family. **For a language whose promise is learned computation,
the neural lineage is the one to enable** — while borrowing two classical
ideas that remain unbeatable: linear prediction and entropy coding (§5).

## 2. Anatomy of the state of the art

Every modern neural codec (SoundStream → EnCodec → DAC → WavTokenizer/SNAC)
is the same skeleton:

```
waveform ──► Encoder (causal conv1d stack, strided downsampling ×~320)
        ──► Quantizer (discrete bottleneck — THE heart, §3)
        ──► Decoder (transposed convs, mirror image)
        ──► reconstructed waveform
```

trained end-to-end with a cocktail of losses:

- **Multi-scale mel/STFT reconstruction loss** (L1 on mel spectrograms at
  window lengths 32→2048, hop = window/4) — the workhorse; the small windows
  capture transients, the large ones capture pitch.
- **Adversarial loss** — discriminators: multi-period waveform (MPD),
  multi-scale waveform (MSD), and the modern winner, the **complex multi-scale
  STFT discriminator** (real+imaginary parts, so phase errors are punished —
  magnitude-only discriminators literally cannot see phase).
- **Commitment + codebook losses** where VQ is used (§3).

The decoder-side activation that mattered: **Snake** (`x + sin²(αx)/α`,
BigVGAN/DAC) — audio is periodic and ReLU-family activations extrapolate
periodicity terribly; Snake bakes the inductive bias in. DAC reported it as
one of its most influential changes.

**Streaming** is a property of the convolutions, not of the model: causal
conv1d (padding only toward the past) + explicit per-layer state carried
between frames. Same weights, two execution modes — offline (whole signal)
and streaming (frame-by-frame with state). StreamLSC formalizes the streaming
trio: boundary-cached causal convolution, intra-frame normalization,
RNN-mode sequence models.

## 3. The quantization evolution — where the war is fought

The discrete bottleneck is where compression happens; everything else is
machinery around it. Five generations:

1. **RVQ** (SoundStream): quantize the latent, then recursively quantize the
   residual with the next codebook. Bitrate = n_codebooks × log2(size) × frame
   rate. Up to 80 codebooks for scalable quality.
2. **Improved RVQ** (DAC/RVQGAN): project to a very low-dimensional space
   (8 dims!) before lookup — kills codebook collapse; L2-normalize so lookup
   is cosine similarity; explicit MSE codebook loss instead of EMA; quantizer
   dropout during training so *one* model serves *every* bitrate.
3. **FSQ — finite scalar quantization** (Mentzer 2024): no learned codebook at
   all. Project to few dimensions, tanh, quantize each scalar to L fixed
   levels. Implicit codebook = the product of the levels. **No collapse, no
   commitment loss, no codebook storage, no reseeding** — the entire failure
   mode taxonomy of VQ disappears. Near-full utilization at huge sizes.
   The 2025 trend (scaled transformer codecs) confirms FSQ at very low bitrate.
4. **Single-codebook extreme compression** (WavTokenizer): 40–75 tokens/sec
   at 24 kHz — one second of audio in ~400 bits before entropy coding —
   with SOTA reconstruction, by widening the VQ space, the context window,
   and putting an inverse-STFT structure in the decoder.
5. **Multi-scale RVQ** (SNAC): quantizers at *different temporal resolutions*
   — coarse structure cheaply, fine detail where it matters.

**Honest reading**: VQ with all its machinery is being displaced. FSQ-style
scalar quantization is simpler, needs no extra losses, stores nothing, and
wins at low bitrate. For a language aiming at "a user can invent the next
one", the lesson is that the quantizer must be *userland code*, not a
builtin — the field replaces it every eighteen months.

## 4. Memory — the LPCNet lesson

LPCNet is the canonical proof that neural audio can be tiny: real-time
wideband synthesis at **1.6 kb/s on one core of an iPhone 6**, with ~72k
weights — small enough to live in L2 cache. Its three levers:

1. **Let linear prediction do the work.** The network predicts only the
   *residual* after classic LPC removal — the cheap math carries the signal,
   the expensive math carries the innovation. This is the classical inheritance
   worth keeping.
2. **Small sparse recurrent state**, not big dense transformers: a sparse GRU
   at 10% density performs like a dense one a fraction of its cost.
3. **Complexity is per-sample, so everything counts**: GRUs and conv1d beat
   attention at sample rate. WavTokenizer/DAC put transformers in the *frame-
   rate* part of the network only — 40–75 frames/sec, not 24,000 samples/sec.

Modern low-bitrate codecs add: quantize in 8-dimensional space (DAC), FSQ
with zero codebook storage, shared weights across RVQ stages.

## 5. The bitstream — the part demos forget

**Tokens are not compression until they are entropy-coded.** An RVQ index is
log2(N) bits regardless of how predictable it is; a Huffman/arithmetic coder
driven by a probability model transmits in ~entropy bits. LMCodec showed
coarse-token entropy coding is what reaches the real low bitrates; the 2026
entropy-constrained codecs go further and train the entropy model *into* the
loop (rate estimation during training, arithmetic coding at inference) for
large BD-rate savings. A serious codec therefore has four parts:

```
encoder → quantizer → tokens → entropy coder → bits
decoder ← dequantizer ← tokens ← entropy decoder ← bits
```

and the entropy model (typically a small causal transformer or RNN over token
sequences) is itself a learned component.

## 6. Measurement — what "faithful" means in numbers

- **PESQ** — two decades old and still among the best-correlated with human
  judgment (ρ≈0.9 in the 2026 Interspeech study). Speech.
- **ViSQOL** — the modern perceptual standard for general audio.
- **SI-SDR** — distortion, scale-invariant.
- **STOI** — intelligibility specifically.
- **Mel distance** — the training loss doubles as a cheap eval.
- **UTMOS/DNSMOS/NISQA** — no-reference MOS predictors for large sweeps.

A Galva codec benchmark should report SI-SDR + mel distance natively (both
computable in Galva itself) and PESQ/ViSQOL externally against reference tools.

## 7. Robustness

- **Quantizer dropout** (DAC): train with random subsets of quantizers → one
  model, any bitrate, graceful degradation when the channel drops packets.
- **Noise injection blocks** (SNAC): input-dependent noise improves codebook
  utilization and reconstruction.
- **Packet loss concealment** in the classical world is a decoder-side
  interpolation problem; in neural codecs the generative decoder inherently
  hallucinates plausible audio — a strength classical codecs never had.

## 8. What this means for Galva — the primitive gaps

For a user to write *any* of these architectures — today's or 2030's — in
pure Galva, the language needs (gap analysis against what exists):

| Primitive | Status | Needed for |
|---|---|---|
| tensor ops, autodiff, conv2d | exists | everything |
| **conv1d** (stride, dilation, **causal padding**) | gap — conv2d with height 1 is a hack; causal padding is the missing semantic | every codec encoder/decoder |
| **transposed/upsampling conv1d** | gap | every decoder |
| **snake activation** | userland-expressible today (`x + sin(αx)**2/α`) | periodicity fidelity |
| spectrogram/STFT | exists (M10.1) | multi-scale reconstruction loss — needs complex output (real/imag) for the modern discriminator |
| mel filterbank | gap | mel losses, mel inputs everywhere |
| **quantization with straight-through gradient** | gap — needs either a primitive or documented userland pattern | every codec |
| recurrent scan (GRU/LSTM cells) | userland-expressible, but needs to be efficient | LPCNet-style low-memory synthesis, entropy models |
| **bit-level I/O** (bytes, bit packing, arithmetic coding) | gap — currently no byte type | the actual bitstream — without it there is no codec, only a compressor of floats |
| streaming state execution | semantics question — causal conv state carried across calls | real-time operation |

## 9. The strategic answer — why the codec is the universal audio interface

"Audio on every architecture, including ones not invented yet" resolves into
a small set of representations, each already composable through named axes:

1. **Waveform** `[time, channels]` — exists.
2. **Spectrogram/mel** `[time, channels, freq]` — exists modulo mel.
3. **Spikes** — exists via temporal drives (M10.2/10.3).
4. **Codec tokens** `[time, streams]` of integers — *the missing one, and the
   most important*: it is simultaneously the compressed form (storage,
   transmission), the input format transformers natively eat (this is exactly
   how AudioLM/MusicGen model audio — as token language modeling), and a
   reversible representation (the decoder reconstructs the waveform). A future
   architecture nobody has invented yet will consume audio as waveform,
   spectrum, spikes or tokens — and tokens are the only one that is also the
   compression format. **The codec is not one application of the audio
   milestone; it is the keystone of it.**

## 10. Design directions this study supports (to be decided before ADR)

1. **conv1d/causal conv1d/transposed conv1d** as first-class ops with named
   axes — the spine of every audio architecture.
2. **Mel filterbank** (`melSpectrogram` or `spectrogram(..., scale: mel)`).
3. **A quantization surface designed as userland-first**: the straight-through
   estimator as a documented primitive (`ste(x)` or quantize patterns), because
   the field reinvents quantizers constantly — FSQ and RVQ must both be
   writable in pure Galva.
4. **Byte/bit manipulation + arithmetic coding building blocks** — otherwise
   the bitstream cannot exist in-language. This is the least "ML" item and the
   most load-bearing for an actual codec file format.
5. **The reference codec built in pure Galva** as the flagship example:
   LPCNet-inspired small-memory design — causal convs, snake, FSQ, mel losses —
   trained in-Galva, with SI-SDR/mel metrics computed in-Galva.
6. Streaming semantics deliberately deferred or designed — causal conv state
   is a real language-semantics decision deserving its own ADR, not a hack.

---

## 11. Addendum — what 2026 changed (surveyed January 2027)

The field moved fast; four shifts matter for Galva's design:

1. **Semantic–acoustic disentanglement is the 2026 consensus.** SACodec
   (AAAI 2026), SAQCodec, ESDCodec, OmniCodec, STACodec: the trade-off
   "acoustic fidelity vs semantic richness" is solved by *assigning
   specialized quantizers to separate information streams* — a semantic
   stream anchored on frozen SSL codebooks (HuBERT-style) plus an acoustic
   residual stream. At 1.5 kb/s SACodec reports reconstruction perceptually
   comparable to ground truth; SAQCodec operates at **0.30–0.35 kb/s**.
   Design consequence: a codec is no longer one latent stream — the language
   must make multi-stream tensor programs natural (they already are, through
   named axes and records).
2. **The decoder is leaving GANs for flow matching.** Flow Tokenizer (ACL
   2026): conditional flow matching generates raw waveform at 25 tokens/sec
   for 24 kHz, beating GAN codecs at low bitrate; MeanFlow makes
   token-to-waveform **one-step**, 17× real-time-factor improvement;
   EntangleCodec's flow-matching decoder handles speech, music and general
   audio in one model. GAN discriminators (complex multi-scale STFT) remain
   the proven 2024 baseline, but a user must be able to write rectified-flow
   training in Galva — it is ordinary tensor algebra plus an ODE solver loop,
   all expressible; nothing new is strictly required of the language.
3. **Codecs are now trained *for language models*, not just reconstruction.**
   LLM-CODEC (ACL 2026) adds multi-step-predictability objectives (perplexity
   ÷35); MOSS-Audio-Tokenizer goes further: a purely transformer, fully causal,
   end-to-end tokenizer at 1.6B parameters beating CNN codecs across domains —
   **the CNN encoder is no longer obligatory**. conv1d stays essential
   (streaming, low memory), but the scalable direction is homogeneous causal
   transformer blocks — which Galva already writes natively.
4. **Spiking compression exists and the territory is wide open.** "Spiking
   Music" (2024): event-based binary autoencoders compete with VQ codecs on
   piano compression, with emergent synchrony between spike events and key
   strikes. BAE auditory encoding (cochlear filterbank → masking → spikes)
   is PESQ-evaluated; information-theory comparisons rank LIF coding best in
   coding+computational+energy efficiency; iBCI neuromorphic compression hits
   94× ratios with 384 bits/channel of memory. **Nobody has a typed,
   trainable, spike-native audio codec pipeline — no framework can express
   one.** This is the territory where Galva has no competitor: the only
   language where the same codec latent can be tokens *or* spike trains,
   trained end-to-end with verified gradients, in real units.

Revised reading of §3: VQ is further displaced (parallel additive VQ,
SimVQ, frozen random codebooks all appeared in 2026) — reinforcing the
decision that quantization is userland, never a builtin.
