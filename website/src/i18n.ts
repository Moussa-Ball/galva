// Landing page strings, English and French. Code samples stay in English and
// live in the component; only prose is translated (AGENTS.md §8).

export type State = 'done' | 'building' | 'planned';

export interface LandingStrings {
  lang: 'en' | 'fr';
  otherLangPath: string;
  otherLangLabel: string;
  metaTitle: string;
  metaDescription: string;
  nav: { language: string; docs: string; academy: string; roadmap: string; github: string; start: string };
  eyebrow: string;
  titleA: string;
  titleEm: string;
  titleB: string;
  sub: string;
  ctaPrimary: string;
  ctaSecondary: string;
  copy: string;
  copied: string;
  chipChecked: string;
  chipExact: string;
  modes: { output: string; text: string; image: string; audio: string; video: string };
  genWords: string[];
  proof: { value: string; label: string }[];
  proofNote: string;
  contract: { kicker: string; title: string; nowT: string; now: string[]; nextT: string; next: string[] };
  axes: { kicker: string; title: string; body: string; points: { title: string; body: string }[] };
  errors: { kicker: string; title: string; body: string; tabs: string[]; note: string };
  engines: {
    kicker: string;
    title: string;
    body: string;
    source: string;
    check: string;
    interp: string;
    interpSub: string;
    native: string;
    nativeSub: string;
    same: string;
    benchTitle: string;
    benchNote: string;
  };
  debugger: {
    kicker: string;
    title: string;
    body: string;
    points: { title: string; body: string }[];
    note: string;
  };
  brain: {
    kicker: string;
    title: string;
    body: string;
    points: { title: string; body: string }[];
    note: string;
    legend: { excitatory: string; inhibitory: string; time: string };
  };
  domains: { kicker: string; title: string; body: string; items: { title: string; state: State }[] };
  studio: {
    kicker: string;
    badge: string;
    title: string;
    body: string;
    principles: { title: string; body: string }[];
    note: string;
    shots: { frame: string; code: string; sketch: string; model: string };
  };
  roadmap: {
    kicker: string;
    title: string;
    body: string;
    labels: Record<State, string>;
    milestones: { id: string; title: string; state: State }[];
  };
  cta: { title: string; body: string; primary: string };
  footer: {
    tagline: string;
    learn: string;
    project: string;
    whatIs: string;
    install: string;
    firstModel: string;
    errors: string;
    roadmap: string;
    contributing: string;
    creator: string;
    license: string;
  };
}

export const en: LandingStrings = {
  lang: 'en',
  otherLangPath: '/fr/',
  otherLangLabel: 'FR',
  metaTitle: 'Galva — the programming language for AI',
  metaDescription:
    'Galva is an open-source programming language for artificial intelligence: named tensor axes, errors caught before running, native binaries byte-exact with the reference interpreter.',
  nav: { language: 'Language', docs: 'Docs', academy: 'Academy', roadmap: 'Roadmap', github: 'GitHub', start: 'Get started' },
  eyebrow: 'Open source · early development · built in the open',
  titleA: 'AI you can',
  titleEm: 'actually',
  titleB: 'read.',
  sub: 'Galva is a compiled programming language for artificial intelligence. Tensor axes have names, mistakes are caught before anything runs, and the same program compiles to a native binary.',
  ctaPrimary: 'Read the docs',
  ctaSecondary: 'Star on GitHub',
  copy: 'Copy',
  copied: 'Copied',
  chipChecked: 'Checked before it runs',
  chipExact: 'Native = interpreter, byte for byte',
  modes: { output: 'output', text: 'text', image: 'image', audio: 'audio', video: 'video' },
  genWords: ['every', 'axis', 'has', 'a', 'name,', 'every', 'shape', 'is', 'checked', 'before', 'it', 'runs.'],
  proof: [
    { value: '310×', label: 'faster recursion, native binary vs interpreter' },
    { value: '95.88%', label: 'MNIST test accuracy, model written in Galva' },
    { value: '0 B', label: 'difference between native and interpreter output' },
    { value: '443', label: 'automated tests, run green before every push' },
  ],
  proofNote:
    'fib(32) on the development machine: 4.67 s interpreted, 0.015 s native — a scalar microbenchmark. Tensor workloads are benchmarked too: CUDA trains 2× faster than the CPU oracle on the standing benchmark. Methods in benches/.',
  axes: {
    kicker: '01 — Named axes',
    title: 'Dimensions have names. Bugs lose their hiding place.',
    body: 'In most AI code a tensor is a pile of anonymous numbers, and a transposed axis fails silently. In Galva, each axis carries the name of the variable that sized it — so the compiler knows what you mean.',
    points: [
      { title: 'No positions', body: 'Contract over headDim, not over axis −1.' },
      { title: 'Checked everywhere', body: 'Shapes flow through functions and modules.' },
      { title: 'Readable by anyone', body: 'The code says what the whiteboard said.' },
    ],
  },
  contract: {
    kicker: 'The contract',
    title: 'What is true today. What is under construction. Never mixed up.',
    nowT: 'True today',
    now: [
      'AI code you can actually read — axes have names, the standard library is written in Galva, and the academy walks you through real programs line by line.',
      'Mistakes cost at compile time — shapes, axes and types are checked before anything runs, not twenty minutes into a training loop.',
      'One program, two engines — interpreted, or compiled ahead-of-time to a native binary byte-exact with the oracle. Verified on Linux; macOS and Windows are not claimed until they are tested.',
      'Real training on the GPU — a small GPT trains end-to-end on CUDA, within documented numerical tolerances of the CPU oracle, 2× faster on the standing benchmark (benches/device-times.sh).',
      'A learning debugger that exists — the first NaN is localized with the step, the layer and the source line, on CPU and GPU alike.',
      'A spiking cortex you can train — neurons in real units, geometry-aware connectivity, STDP, and surrogate-gradient training through your own equations (M9, in the interpreter).',
    ],
    nextT: 'Under construction',
    next: [
      'Galva Studio — the dedicated deep-learning IDE, in design today (below). The language server that powers it is milestone M8.',
      'Modalities and deployment — vision, audio and video axes, RL environments, a WASM/WebGPU target and serving (M10, underway).',
      'Bigger scale — CUDA convolutions and graphs, IR-driven fusion, large models across GPUs (M10–M11).',
    ],
  },
  errors: {
    kicker: '02 — Safe before running',
    title: 'Errors that explain themselves.',
    body: 'galva check reads the whole program before it runs. Each diagnostic says what is wrong, where the conflicting value came from, and how to fix it. These are real outputs of today’s compiler.',
    tabs: ['Shapes', 'Units', 'Absent values'],
    note: 'Unmodified output of galva check.',
  },
  engines: {
    kicker: '03 — One program, two engines',
    title: 'An interpreter you can trust. A compiler that proves it.',
    body: 'The reference interpreter is the oracle. The LLVM backend compiles the same program to a native executable, and every example in the test suite must print exactly the same bytes in both.',
    source: 'your program',
    check: 'static checking',
    interp: 'Interpreter',
    interpSub: 'reference oracle',
    native: 'LLVM 18',
    nativeSub: 'native executable',
    same: 'identical output',
    benchTitle: 'fib(32), wall time',
    benchNote: 'Development machine, release build, measured 2026-12-09. Scalar recursion only.',
  },
  debugger: {
    kicker: '04 — Debuggable learning',
    title: 'When training fails, the machine says where.',
    body: 'A NaN twenty minutes into a run usually means an hour of print statements. In Galva, watch is on by default: the first non-finite value stops the run with the step, the layer and the source line — forward or backward, CPU or GPU. These are real, unmodified outputs.',
    points: [
      { title: 'Localized, not vague', body: 'Step, layer, line — and which operation created the first non-finite value, its inputs having been finite.' },
      { title: 'Sentinels that stay silent', body: 'Exploding gradients, dead units, router collapse — disclosed thresholds, zero warnings on healthy training.' },
      { title: 'Replay the fault', body: 'galva debug re-runs deterministically and dumps what the inputs were made of at the exact fault.' },
    ],
    note: 'Unmodified outputs of galva run and galva debug. Measured cost of watch: CPU +22%, CUDA +9.5% — published with its method in benches/watch-cost.sh.',
  },
  brain: {
    kicker: '05 — Brain-inspired',
    title: 'Neurons that spike. Gradients that flow anyway.',
    body: 'Physical units are checked before the first timestep. Populations live on grids, connectivity falls off with distance, synapses learn by STDP — and when it is time to train, backprop flows through the neuron equations you wrote, differentiated exactly. Below: a real raster recorded by the interpreter, replayed.',
    points: [
      { title: 'Biology in real units', body: 'tau in ms, voltages in mV, distances in µm — a unit error is a compile error, not a silent NaN.' },
      { title: 'Geometry-aware connectivity', body: 'at grid positions neurons; dist shapes chance, weight and delay pair by pair.' },
      { title: 'Train what you declared', body: 'Surrogate-gradient BPTT differentiates your own each step/when equations — any declared neuron is trainable, no framework kernels.' },
    ],
    note: 'The raster above is unmodified interpreter output — 468 recorded spikes from a deterministic seeded microcircuit (40 excitatory, 12 inhibitory). Replay of the real recording, not an illustration.',
    legend: { excitatory: 'excitatory · 40 neurons', inhibitory: 'inhibitory · 12 neurons', time: 'time (ms)' },
  },
  domains: {
    kicker: '06 — One grammar',
    title: 'Every kind of intelligence, the same few ideas.',
    body: 'Text, vision, audio, robots, spiking neurons. Galva is designed so one small grammar covers them all. Here is honestly where each stands.',
    items: [
      { title: 'Text & LLMs', state: 'building' },
      { title: 'Classical ML', state: 'building' },
      { title: 'Vision', state: 'planned' },
      { title: 'Image generation', state: 'planned' },
      { title: 'Audio & speech', state: 'planned' },
      { title: 'Video', state: 'planned' },
      { title: 'Robotics & RL', state: 'planned' },
      { title: 'Graphs', state: 'planned' },
      { title: 'Fine-tuning', state: 'planned' },
      { title: 'Spiking neurons', state: 'done' },
      { title: 'Deployment', state: 'planned' },
      { title: 'Multi-GPU', state: 'planned' },
    ],
  },
  studio: {
    kicker: '07 — In design',
    badge: 'design — no software yet',
    title: 'Galva Studio. The IDE this language deserves.',
    body: 'Most editors treat deep learning as text with plugins. Galva Studio is designed around what it actually is: a training run you can scrub, shapes you can see, evidence you can click. It is a design today — nothing on this page is a product. The language server that powers it is milestone M8.',
    principles: [
      { title: 'Training is a timeline', body: 'Loss, gradient health and sentinel warnings on a strip you scrub — every point is a step you can inspect, down to the tensors it produced.' },
      { title: 'One color per axis', body: 'tokens, heads, dim keep their color from the code to the shapes panel to the architecture diagram — you watch each axis appear, contract and vanish.' },
      { title: 'Research without code', body: 'A sketch canvas for scientists: paint the data, draw the activation curve, connect the blocks — the canvas writes real Galva and runs it on the real interpreter.' },
      { title: 'The agent shows evidence', body: 'Every claim links to the step and tensor it comes from. Fixes are applied in the open — diffed, replayed, never silent.' },
    ],
    note: 'The design is complete — twelve areas, from the sketch canvas to integrated source control — and it will be built as a native application, in the open, as M8 lands.',
    shots: {
      frame: 'rendered from the interactive design prototype — not a running product',
      code: 'The editor: shapes beside the code, the training timeline below — the exact step where a hand-written softmax overflows, and the fix it suggests.',
      sketch: 'The sketch canvas: paint the data, connect the blocks — the canvas writes real Galva and runs it on the real interpreter.',
      model: 'The axis-path diagram: every axis keeps its color from input to output — you watch heads appear and keys vanish.',
    },
  },
  roadmap: {
    kicker: '08 — Roadmap',
    title: 'Nothing here is exaggerated.',
    body: 'A feature is available, being built, or planned. Nothing else is claimed.',
    labels: { done: 'Available', building: 'Being built', planned: 'Planned' },
    milestones: [
      { id: 'M0', title: 'Foundations', state: 'done' },
      { id: 'M1', title: 'Syntax', state: 'done' },
      { id: 'M2', title: 'Static checking', state: 'done' },
      { id: 'M3', title: 'Interpreter', state: 'done' },
      { id: 'M4', title: 'Standard library', state: 'done' },
      { id: 'M5', title: 'Native compiler', state: 'done' },
      { id: 'M6', title: 'CUDA', state: 'done' },
      { id: 'M7', title: 'Learning debugger', state: 'done' },
      { id: 'M8', title: 'Editor tooling', state: 'planned' },
      { id: 'M9', title: 'Brain-inspired', state: 'done' },
      { id: 'M10', title: 'Modalities', state: 'building' },
      { id: 'M11', title: 'Large models', state: 'planned' },
    ],
  },
  cta: {
    title: 'Built in the open.',
    body: 'Every milestone lands in the repository as it is built. Clone it, read the standard library, run the examples.',
    primary: 'Get started',
  },
  footer: {
    tagline: 'The programming language for artificial intelligence.',
    learn: 'Learn',
    project: 'Project',
    whatIs: 'What is Galva?',
    install: 'Installation',
    firstModel: 'Your first model',
    errors: 'Error messages',
    roadmap: 'Roadmap',
    contributing: 'Contributing',
    creator: 'Created by Moussa Ball',
    license: 'Apache-2.0 or MIT',
  },
};

export const fr: LandingStrings = {
  lang: 'fr',
  otherLangPath: '/',
  otherLangLabel: 'EN',
  metaTitle: 'Galva — le langage de programmation pour l’IA',
  metaDescription:
    'Galva est un langage de programmation open source pour l’intelligence artificielle\u00a0: axes de tenseurs nommés, erreurs détectées avant l’exécution, binaires natifs identiques à l’interpréteur de référence.',
  nav: { language: 'Langage', docs: 'Docs', academy: 'Académie', roadmap: 'Feuille de route', github: 'GitHub', start: 'Commencer' },
  eyebrow: 'Open source · en développement · construit en public',
  titleA: 'L’IA que l’on peut',
  titleEm: 'vraiment',
  titleB: 'lire.',
  sub: 'Galva est un langage compilé pour l’intelligence artificielle. Les axes des tenseurs portent des noms, les erreurs sont détectées avant toute exécution, et le même programme se compile en binaire natif.',
  ctaPrimary: 'Lire la documentation',
  ctaSecondary: 'Voir sur GitHub',
  copy: 'Copier',
  copied: 'Copié',
  chipChecked: 'Vérifié avant d’être exécuté',
  chipExact: 'Natif = interpréteur, octet pour octet',
  modes: { output: 'sortie', text: 'texte', image: 'image', audio: 'son', video: 'vidéo' },
  genWords: ['chaque', 'axe', 'a', 'un', 'nom,', 'chaque', 'forme', 'est', 'vérifiée', 'avant', 'de', 'tourner.'],
  proof: [
    { value: '310×', label: 'plus rapide en récursion, binaire natif contre interpréteur' },
    { value: '95,88\u00a0%', label: 'de précision MNIST en test, modèle écrit en Galva' },
    { value: '0 o', label: 'de différence entre la sortie native et celle de l’interpréteur' },
    { value: '443', label: 'tests automatisés, exécutés verts avant chaque push' },
  ],
  proofNote:
    'fib(32) sur la machine de développement\u00a0: 4,67\u00a0s interprété, 0,015\u00a0s en natif — un micro-benchmark scalaire. Les charges tensorielles sont benchmarkées aussi\u00a0: CUDA entraîne 2× plus vite que l’oracle CPU sur le benchmark de référence. Méthodes dans benches/.',
  axes: {
    kicker: '01 — Axes nommés',
    title: 'Les dimensions ont des noms. Les bugs n’ont plus où se cacher.',
    body: 'Dans la plupart des codes d’IA, un tenseur est une pile de nombres anonymes, et un axe inversé échoue en silence. En Galva, chaque axe porte le nom de la variable qui fixe sa taille — le compilateur sait donc ce que vous voulez dire.',
    points: [
      { title: 'Pas de positions', body: 'On contracte sur headDim, pas sur l’axe −1.' },
      { title: 'Vérifié partout', body: 'Les formes traversent fonctions et modules.' },
      { title: 'Lisible par tous', body: 'Le code dit ce que disait le tableau blanc.' },
    ],
  },
  contract: {
    kicker: 'Le contrat',
    title: 'Ce qui est vrai aujourd’hui. Ce qui est en construction. Jamais mélangé.',
    nowT: 'Vrai aujourd’hui',
    now: [
      'Du code d’IA réellement lisible — les axes ont des noms, la bibliothèque standard est écrite en Galva, et l’académie vous guide dans de vrais programmes ligne par ligne.',
      'Les erreurs se paient à la compilation — formes, axes et types sont vérifiés avant toute exécution, pas vingt minutes dans une boucle d’entraînement.',
      'Un programme, deux moteurs — interprété, ou compilé à l’avance en binaire natif identique à l’octet près à l’oracle. Vérifié sur Linux\u00a0; macOS et Windows ne sont pas revendiqués tant qu’ils ne sont pas testés.',
      'Un vrai entraînement sur GPU — un petit GPT s’entraîne de bout en bout sur CUDA, dans les tolérances numériques documentées de l’oracle CPU, 2× plus vite sur le benchmark de référence (benches/device-times.sh).',
      'Un débogueur d’apprentissage qui existe — le premier NaN est localisé avec le pas, la couche et la ligne de source, sur CPU comme sur GPU.',
      'Un cortex à impulsions que l’on entraîne — neurones en vraies unités, connectivité géométrique, STDP et entraînement par gradients de substitution à travers vos propres équations (M9, dans l’interpréteur).',
    ],
    nextT: 'En construction',
    next: [
      'Galva Studio — l’IDE dédié au deep learning, en conception aujourd’hui (ci-dessous). Le serveur de langage qui l’alimente est le milestone M8.',
      'Modalités et déploiement — axes vision, audio et vidéo, environnements RL, cible WASM/WebGPU et service (M10, en cours).',
      'Plus grande échelle — convolutions et graphes CUDA, fusion guidée par IR, grands modèles sur plusieurs GPU (M10–M11).',
    ],
  },
  errors: {
    kicker: '02 — Sûr avant l’exécution',
    title: 'Des erreurs qui s’expliquent.',
    body: 'galva check lit tout le programme avant qu’il ne tourne. Chaque diagnostic dit ce qui ne va pas, d’où vient la valeur en conflit, et comment corriger. Ce sont de vraies sorties du compilateur actuel.',
    tabs: ['Formes', 'Unités', 'Valeurs absentes'],
    note: 'Sortie non retouchée de galva check.',
  },
  engines: {
    kicker: '03 — Un programme, deux moteurs',
    title: 'Un interpréteur digne de confiance. Un compilateur qui le prouve.',
    body: 'L’interpréteur de référence sert d’oracle. Le backend LLVM compile le même programme en exécutable natif, et chaque exemple de la suite de tests doit afficher exactement les mêmes octets dans les deux.',
    source: 'votre programme',
    check: 'vérification statique',
    interp: 'Interpréteur',
    interpSub: 'oracle de référence',
    native: 'LLVM 18',
    nativeSub: 'exécutable natif',
    same: 'sortie identique',
    benchTitle: 'fib(32), temps réel',
    benchNote: 'Machine de développement, build release, mesuré le 09/12/2026. Récursion scalaire uniquement.',
  },
  debugger: {
    kicker: '04 — Apprentissage déboguable',
    title: 'Quand l’entraînement échoue, la machine dit où.',
    body: 'Un NaN vingt minutes après le départ signifie d’habitude une heure de print. En Galva, watch est actif par défaut\u00a0: la première valeur non finie arrête le run avec le pas, la couche et la ligne de source — en forward comme en backward, sur CPU comme sur GPU. Ce sont de vraies sorties, non retouchées.',
    points: [
      { title: 'Localisé, pas vague', body: 'Le pas, la couche, la ligne — et quelle opération a créé la première valeur non finie, ses entrées étant finies.' },
      { title: 'Des sentinelles silencieuses', body: 'Explosion de gradients, neurones morts, effondrement de routeur — seuils divulgués, zéro avertissement sur un entraînement sain.' },
      { title: 'Rejouez la faute', body: 'galva debug relance de façon déterministe et dépose l’autopsie de ce dont les entrées étaient faites à la faute exacte.' },
    ],
    note: 'Sorties non retouchées de galva run et galva debug. Coût mesuré de watch\u00a0: CPU +22\u00a0%, CUDA +9,5\u00a0% — publié avec sa méthode dans benches/watch-cost.sh.',
  },
  brain: {
    kicker: '05 — Inspiré du cerveau',
    title: 'Des neurones qui tirent. Des gradients qui coulent quand même.',
    body: 'Les unités physiques sont vérifiées avant le premier pas de temps. Les populations vivent sur des grilles, la connectivité décroît avec la distance, les synapses apprennent par STDP — et au moment d’entraîner, la rétropropagation traverse les équations du neurone que vous avez écrites, différenciées exactement. Ci-dessous : un vrai raster enregistré par l’interpréteur, rejoué.',
    points: [
      { title: 'La biologie en vraies unités', body: 'tau en ms, voltages en mV, distances en µm — une erreur d’unité est une erreur de compilation, pas un NaN silencieux.' },
      { title: 'Connectivité géométrique', body: 'at grid positionne les neurones ; dist façonne chance, poids et délai paire par paire.' },
      { title: 'Entraînez ce que vous déclarez', body: 'Le BPTT à gradients de substitution différencie vos propres équations each step/when — tout neurone déclaré est entraînable, sans kernels de framework.' },
    ],
    note: 'Le raster ci-dessus est la sortie non retouchée de l’interpréteur — 468 impulsions enregistrées d’un microcircuit déterministe seedé (40 excitatoires, 12 inhibitoires). Rejeu de l’enregistrement réel, pas une illustration.',
    legend: { excitatory: 'excitatoire · 40 neurones', inhibitory: 'inhibitoire · 12 neurones', time: 'temps (ms)' },
  },
  domains: {
    kicker: '06 — Une seule grammaire',
    title: 'Toutes les formes d’intelligence, les mêmes idées.',
    body: 'Texte, vision, audio, robots, neurones à impulsions\u00a0: Galva est conçu pour qu’une petite grammaire couvre tout. Voici honnêtement où en est chacun.',
    items: [
      { title: 'Texte et LLM', state: 'building' },
      { title: 'ML classique', state: 'building' },
      { title: 'Vision', state: 'planned' },
      { title: 'Génération d’images', state: 'planned' },
      { title: 'Audio et parole', state: 'planned' },
      { title: 'Vidéo', state: 'planned' },
      { title: 'Robotique et RL', state: 'planned' },
      { title: 'Graphes', state: 'planned' },
      { title: 'Fine-tuning', state: 'planned' },
      { title: 'Neurones à impulsions', state: 'done' },
      { title: 'Déploiement', state: 'planned' },
      { title: 'Multi-GPU', state: 'planned' },
    ],
  },
  studio: {
    kicker: '07 — En conception',
    badge: 'conception — aucun logiciel encore',
    title: 'Galva Studio. L’IDE que ce langage mérite.',
    body: 'La plupart des éditeurs traitent le deep learning comme du texte avec des plugins. Galva Studio est conçu autour de ce qu’il est vraiment\u00a0: un entraînement que l’on parcourt, des formes que l’on voit, des preuves que l’on clique. C’est une conception aujourd’hui — rien sur cette page n’est un produit. Le serveur de langage qui l’alimente est le milestone M8.',
    principles: [
      { title: 'L’entraînement est une ligne de temps', body: 'Perte, santé des gradients et avertissements des sentinelles sur une bande que l’on parcourt — chaque point est un pas inspectable, jusqu’aux tenseurs qu’il a produits.' },
      { title: 'Une couleur par axe', body: 'tokens, heads, dim gardent leur couleur du code au panneau des formes jusqu’au diagramme d’architecture — on voit chaque axe apparaître, se contracter et disparaître.' },
      { title: 'La recherche sans code', body: 'Un canvas à schémas pour les scientifiques\u00a0: peignez les données, dessinez la courbe d’activation, connectez les blocs — le canvas écrit du vrai Galva et l’exécute sur le vrai interpréteur.' },
      { title: 'L’agent montre ses preuves', body: 'Chaque affirmation renvoie au pas et au tenseur d’où elle vient. Les corrections s’appliquent au grand jour — diffées, rejouées, jamais silencieuses.' },
    ],
    note: 'La conception est complète — douze zones, du canvas de schémas au contrôle de source intégré — et sera construite comme une application native, au grand jour, à mesure que M8 avance.',
    shots: {
      frame: 'rendu du prototype de conception interactif — pas un produit qui tourne',
      code: 'L’éditeur\u00a0: les formes à côté du code, la ligne de temps de l’entraînement en dessous — le pas exact où un softmax écrit à la main déborde, et la correction proposée.',
      sketch: 'Le canvas à schémas\u00a0: peignez les données, connectez les blocs — le canvas écrit du vrai Galva et l’exécute sur le vrai interpréteur.',
      model: 'Le diagramme de chemins d’axes\u00a0: chaque axe garde sa couleur de l’entrée à la sortie — on voit heads apparaître et keys disparaître.',
    },
  },
  roadmap: {
    kicker: '08 — Feuille de route',
    title: 'Rien n’est exagéré ici.',
    body: 'Une fonctionnalité est disponible, en construction ou prévue. Rien d’autre n’est affirmé.',
    labels: { done: 'Disponible', building: 'En construction', planned: 'Prévu' },
    milestones: [
      { id: 'M0', title: 'Fondations', state: 'done' },
      { id: 'M1', title: 'Syntaxe', state: 'done' },
      { id: 'M2', title: 'Vérification statique', state: 'done' },
      { id: 'M3', title: 'Interpréteur', state: 'done' },
      { id: 'M4', title: 'Bibliothèque standard', state: 'done' },
      { id: 'M5', title: 'Compilateur natif', state: 'done' },
      { id: 'M6', title: 'CUDA', state: 'done' },
      { id: 'M7', title: 'Débogueur d’apprentissage', state: 'done' },
      { id: 'M8', title: 'Outillage éditeur', state: 'planned' },
      { id: 'M9', title: 'Inspiré du cerveau', state: 'done' },
      { id: 'M10', title: 'Modalités', state: 'building' },
      { id: 'M11', title: 'Grands modèles', state: 'planned' },
    ],
  },
  cta: {
    title: 'Construit en public.',
    body: 'Chaque jalon arrive dans le dépôt au fil de sa construction. Clonez-le, lisez la bibliothèque standard, lancez les exemples.',
    primary: 'Commencer',
  },
  footer: {
    tagline: 'Le langage de programmation pour l’intelligence artificielle.',
    learn: 'Apprendre',
    project: 'Projet',
    whatIs: 'Qu’est-ce que Galva\u00a0?',
    install: 'Installation',
    firstModel: 'Votre premier modèle',
    errors: 'Messages d’erreur',
    roadmap: 'Feuille de route',
    contributing: 'Contribuer',
    creator: 'Créé par Moussa Ball',
    license: 'Apache-2.0 ou MIT',
  },
};
