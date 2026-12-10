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
  modes: { text: string; image: string; audio: string; video: string };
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
  domains: { kicker: string; title: string; body: string; items: { title: string; state: State }[] };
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
  modes: { text: 'text', image: 'image', audio: 'audio', video: 'video' },
  genWords: ['every', 'axis', 'has', 'a', 'name,', 'every', 'shape', 'is', 'checked', 'before', 'it', 'runs.'],
  proof: [
    { value: '310×', label: 'faster recursion, native binary vs interpreter' },
    { value: '95.88%', label: 'MNIST test accuracy, model written in Galva' },
    { value: '0 B', label: 'difference between native and interpreter output' },
    { value: '255', label: 'automated tests, green on every push' },
  ],
  proofNote:
    'fib(32) on the development machine: 4.67 s interpreted, 0.015 s native. A scalar microbenchmark — tensor workloads are not claimed yet. Method in benches/README.md.',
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
      'One native toolchain — linux, macOS, windows, compiled from source, byte-exact with the reference interpreter.',
    ],
    nextT: 'Under construction',
    next: [
      'Faster prototyping — the compile-time loop is designed to collapse debugging time; it becomes true as the toolchain completes.',
      'Closer to the hardware — ahead-of-time native compilation with whole-model memory planning and fusion. No memory claims until a benchmark in benches/ proves one.',
      'GPU — CUDA backend in design, CPU-first today.',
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
  domains: {
    kicker: '04 — One grammar',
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
      { title: 'Spiking neurons', state: 'planned' },
      { title: 'Deployment', state: 'planned' },
      { title: 'Multi-GPU', state: 'planned' },
    ],
  },
  roadmap: {
    kicker: '05 — Roadmap',
    title: 'Nothing here is exaggerated.',
    body: 'A feature is available, being built, or planned. Nothing else is claimed.',
    labels: { done: 'Available', building: 'Being built', planned: 'Planned' },
    milestones: [
      { id: 'M0', title: 'Foundations', state: 'done' },
      { id: 'M1', title: 'Syntax', state: 'done' },
      { id: 'M2', title: 'Static checking', state: 'building' },
      { id: 'M3', title: 'Interpreter', state: 'done' },
      { id: 'M4', title: 'Standard library', state: 'building' },
      { id: 'M5', title: 'Native compiler', state: 'done' },
      { id: 'M6', title: 'CUDA', state: 'planned' },
      { id: 'M7', title: 'Learning debugger', state: 'planned' },
      { id: 'M8', title: 'Editor tooling', state: 'planned' },
      { id: 'M9', title: 'Brain-inspired', state: 'planned' },
      { id: 'M10', title: 'Modalities', state: 'planned' },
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
  modes: { text: 'texte', image: 'image', audio: 'son', video: 'vidéo' },
  genWords: ['chaque', 'axe', 'a', 'un', 'nom,', 'chaque', 'forme', 'est', 'vérifiée', 'avant', 'de', 'tourner.'],
  proof: [
    { value: '310×', label: 'plus rapide en récursion, binaire natif contre interpréteur' },
    { value: '95,88\u00a0%', label: 'de précision MNIST en test, modèle écrit en Galva' },
    { value: '0 o', label: 'de différence entre la sortie native et celle de l’interpréteur' },
    { value: '255', label: 'tests automatisés, verts à chaque push' },
  ],
  proofNote:
    'fib(32) sur la machine de développement\u00a0: 4,67\u00a0s interprété, 0,015\u00a0s en natif. Un micro-benchmark scalaire — rien n’est encore affirmé sur les tenseurs. Méthode dans benches/README.md.',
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
      'Une seule chaîne native — linux, macOS, windows, compilée depuis la source, à l’octet près identique à l’interpréteur de référence.',
    ],
    nextT: 'En construction',
    next: [
      'Prototypage plus rapide — la boucle de compilation est conçue pour effondrer le temps de débogage ; elle deviendra vraie à mesure que la chaîne se complète.',
      'Plus proche du hardware — compilation native anticipée, planification mémoire du modèle entier et fusion. Aucune affirmation mémoire tant qu’un benchmark dans benches/ ne l’a prouvée.',
      'GPU — backend CUDA en conception, CPU d’abord aujourd’hui.',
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
  domains: {
    kicker: '04 — Une seule grammaire',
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
      { title: 'Neurones à impulsions', state: 'planned' },
      { title: 'Déploiement', state: 'planned' },
      { title: 'Multi-GPU', state: 'planned' },
    ],
  },
  roadmap: {
    kicker: '05 — Feuille de route',
    title: 'Rien n’est exagéré ici.',
    body: 'Une fonctionnalité est disponible, en construction ou prévue. Rien d’autre n’est affirmé.',
    labels: { done: 'Disponible', building: 'En construction', planned: 'Prévu' },
    milestones: [
      { id: 'M0', title: 'Fondations', state: 'done' },
      { id: 'M1', title: 'Syntaxe', state: 'done' },
      { id: 'M2', title: 'Vérification statique', state: 'building' },
      { id: 'M3', title: 'Interpréteur', state: 'done' },
      { id: 'M4', title: 'Bibliothèque standard', state: 'building' },
      { id: 'M5', title: 'Compilateur natif', state: 'done' },
      { id: 'M6', title: 'CUDA', state: 'planned' },
      { id: 'M7', title: 'Débogueur d’apprentissage', state: 'planned' },
      { id: 'M8', title: 'Outillage éditeur', state: 'planned' },
      { id: 'M9', title: 'Inspiré du cerveau', state: 'planned' },
      { id: 'M10', title: 'Modalités', state: 'planned' },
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
