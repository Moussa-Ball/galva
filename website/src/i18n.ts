// Landing page strings — English and French, always in sync (project rule).

export interface LandingStrings {
  lang: 'en' | 'fr';
  otherLangPath: string;
  otherLangLabel: string;
  metaTitle: string;
  metaDescription: string;
  badge: string;
  heroTitleA: string;
  heroTitleB: string;
  heroSub: string;
  ctaDocs: string;
  ctaGithub: string;
  navDocs: string;
  navRoadmap: string;
  heroNote: string;
  stats: { value: string; label: string }[];
  statsNote: string;
  problemTitle: string;
  problemSub: string;
  ruleTitle: string;
  rules: { title: string; body: string; code: string }[];
  domainsTitle: string;
  domainsSub: string;
  domains: { title: string; body: string }[];
  errorsTitle: string;
  errorsSub: string;
  statusTitle: string;
  statusSub: string;
  statusAvailable: string;
  statusBuilding: string;
  statusPlanned: string;
  milestones: { id: string; title: string; state: 'done' | 'building' | 'planned' }[];
  ctaTitle: string;
  ctaSub: string;
  ctaButton: string;
  footerCreator: string;
  footerLicense: string;
}

export const en: LandingStrings = {
  lang: 'en',
  otherLangPath: '/fr/',
  otherLangLabel: 'Français',
  metaTitle: 'Galva — the programming language for AI',
  metaDescription:
    'Galva is an open-source programming language designed for artificial intelligence: named tensor axes, honest error messages, native speed on CPU and GPU.',
  badge: 'Open source · In early development',
  heroTitleA: 'AI you can',
  heroTitleB: 'actually read.',
  heroSub:
    'Galva is an open-source programming language designed for artificial intelligence — dimensions with names instead of shape gymnastics, error messages written for humans, native speed on CPU and GPU.',
  ctaDocs: 'Explore the language',
  ctaGithub: 'View on GitHub',
  navDocs: 'Docs',
  navRoadmap: 'Roadmap',
  heroNote: 'A complete mixture-of-experts transformer fits in sixty lines of Galva.',
  stats: [
    { value: '4.0 s → 0.01 s', label: 'fib(32): interpreter vs native binary' },
    { value: '95.88%', label: 'MNIST test accuracy, written in Galva' },
    { value: '0 bytes', label: 'of difference between native and interpreter output' },
    { value: '255', label: 'automated tests, green on every push' },
  ],
  statsNote: 'Measured on the development machine; scalar microbenchmark, command and hardware in benches/README.md.',
  problemTitle: 'AI code should not be a puzzle',
  problemSub:
    'Most AI code is hard to read because dimensions are anonymous numbers. Galva gives every dimension the name of the variable that decides its size — so the compiler knows what you mean, and can tell you when shapes do not fit.',
  ruleTitle: 'Three rules. That is the whole learning curve.',
  rules: [
    {
      title: 'Dimensions have names',
      body: 'With `heads = 64`, the axis is called `heads`. You never count positions or write `-1` again.',
      code: 'dot(q, k, over: headDim)',
    },
    {
      title: 'Data flows forward',
      body: '`->` pipes a value into the next function, the way you would draw it on a whiteboard.',
      code: 'tokens -> embed -> blocks -> norm',
    },
    {
      title: 'Objects fill what they name',
      body: 'Passing `config` to a layer fills every parameter that has the same name. No boilerplate.',
      code: 'Attention(config, sliding: true)',
    },
  ],
  domainsTitle: 'All of machine learning, one grammar',
  domainsSub:
    'Text, images, audio, robots, spiking neurons — the same small set of ideas expresses every domain. Shortcuts for each field arrive as the roadmap lands.',
  domains: [
    { title: 'Text & LLMs', body: 'Transformers, mixture-of-experts, tokenization, generation.' },
    { title: 'Vision', body: 'Image pipelines, ViT, convolutional networks.' },
    { title: 'Image generation', body: 'Diffusion, autoencoders, adversarial training.' },
    { title: 'Audio & speech', body: 'Spectrograms, resampling, sequence models.' },
    { title: 'Video', body: 'One more named axis — nothing else to learn.' },
    { title: 'Robotics & RL', body: 'Agents with senses and actions, timed loops, PPO.' },
    { title: 'Graphs', body: 'Graph networks over nodes and edges.' },
    { title: 'Classical ML', body: 'Clustering, forests and regression on plain tables.' },
    { title: 'Fine-tuning', body: 'Adapters like LoRA on existing models.' },
    { title: 'Deployment', body: 'Quantization, native binaries, serving.' },
    { title: 'Spiking neurons', body: 'Biological neurons with real physical units.' },
    { title: 'Evolution & search', body: 'Population-based training and hyperparameter search.' },
  ],
  errorsTitle: 'Errors written for humans',
  errorsSub:
    'The compiler explains what went wrong, why, and how to fix it — in plain sentences, with your code underlined.',
  statusTitle: 'Where Galva stands',
  statusSub:
    'Galva is being built in the open. This page never exaggerates: a feature is either available, being built, or planned — and nothing else is claimed.',
  statusAvailable: 'Available',
  statusBuilding: 'Being built',
  statusPlanned: 'Planned',
  milestones: [
    { id: 'M0', title: 'Foundations, CI and this website', state: 'done' },
    { id: 'M1', title: 'Syntax: lexer, parser, check and fmt', state: 'done' },
    { id: 'M2', title: 'Static checking: names, types, shapes, none, units', state: 'building' },
    { id: 'M3', title: 'Reference interpreter — MNIST at 95.88%', state: 'done' },
    { id: 'M4', title: 'Standard library: layers, attention, train', state: 'building' },
    { id: 'M5', title: 'Native CPU compiler — byte-exact with the interpreter', state: 'done' },
    { id: 'M6', title: 'CUDA backend', state: 'planned' },
    { id: 'M7', title: 'Learning debugger', state: 'planned' },
    { id: 'M8', title: 'Editor tooling', state: 'planned' },
    { id: 'M9', title: 'Brain-inspired computation', state: 'planned' },
    { id: 'M10', title: 'Modalities and deployment', state: 'planned' },
    { id: 'M11', title: 'Large models across GPUs', state: 'planned' },
  ],
  ctaTitle: 'Follow the build',
  ctaSub:
    'Galva is open source and designed in public — every milestone lands in the repository as it is built.',
  ctaButton: 'Watch the repository',
  footerCreator: 'Created by Moussa Ball',
  footerLicense: 'Open source under Apache-2.0 OR MIT',
};

export const fr: LandingStrings = {
  lang: 'fr',
  otherLangPath: '/',
  otherLangLabel: 'English',
  metaTitle: 'Galva — le langage de programmation pour l’IA',
  metaDescription:
    'Galva est un langage de programmation open source conçu pour l’intelligence artificielle : dimensions nommées, messages d’erreur honnêtes, vitesse native sur CPU et GPU.',
  badge: 'Open source · En développement',
  heroTitleA: 'L’IA qu’on peut',
  heroTitleB: 'vraiment lire.',
  heroSub:
    'Galva est un langage de programmation open source conçu pour l’intelligence artificielle — des dimensions qui portent des noms au lieu de la gymnastique des formes, des messages d’erreur écrits pour les humains, la vitesse native sur CPU et GPU.',
  ctaDocs: 'Explorer le langage',
  ctaGithub: 'Voir sur GitHub',
  navDocs: 'Docs',
  navRoadmap: 'Feuille de route',
  heroNote: 'Un transformer à mixture d’experts complet tient en soixante lignes de Galva.',
  stats: [
    { value: '4,0 s → 0,01 s', label: 'fib(32) : interpréteur contre binaire natif' },
    { value: '95,88 %', label: 'de précision MNIST en test, écrit en Galva' },
    { value: '0 octet', label: 'de différence entre la sortie native et celle de l’interpréteur' },
    { value: '255', label: 'tests automatisés, verts à chaque push' },
  ],
  statsNote: 'Mesuré sur la machine de développement ; micro-benchmark scalaire, commande et matériel dans benches/README.md.',
  problemTitle: 'Le code IA ne devrait pas être un casse-tête',
  problemSub:
    'La plupart du code IA est difficile à lire parce que les dimensions sont des nombres anonymes. Galva donne à chaque dimension le nom de la variable qui décide sa taille — le compilateur sait ce que vous voulez dire et vous prévient quand les formes ne s’accordent pas.',
  ruleTitle: 'Trois règles. C’est toute la courbe d’apprentissage.',
  rules: [
    {
      title: 'Les dimensions ont des noms',
      body: 'Avec `heads = 64`, l’axe s’appelle `heads`. Vous ne comptez plus jamais les positions ni n’écrivez `-1`.',
      code: 'dot(q, k, over: headDim)',
    },
    {
      title: 'Les données coulent vers l’avant',
      body: '`->` envoie une valeur dans la fonction suivante, comme sur un tableau blanc.',
      code: 'tokens -> embed -> blocks -> norm',
    },
    {
      title: 'Les objets remplissent ce qu’ils nomment',
      body: 'Passer `config` à une couche remplit chaque paramètre du même nom. Zéro boilerplate.',
      code: 'Attention(config, sliding: true)',
    },
  ],
  domainsTitle: 'Tout le machine learning, une seule grammaire',
  domainsSub:
    'Texte, images, audio, robots, neurones à impulsions — le même petit ensemble d’idées exprime chaque domaine. Les raccourcis de chaque champ arrivent au fil de la feuille de route.',
  domains: [
    { title: 'Texte et LLM', body: 'Transformers, mixture d’experts, tokenisation, génération.' },
    { title: 'Vision', body: 'Pipelines d’images, ViT, réseaux convolutifs.' },
    { title: 'Génération d’images', body: 'Diffusion, autoencodeurs, entraînement adversarial.' },
    { title: 'Audio et parole', body: 'Spectrogrammes, rééchantillonnage, modèles de séquences.' },
    { title: 'Vidéo', body: 'Un axe nommé de plus — rien d’autre à apprendre.' },
    { title: 'Robotique et RL', body: 'Agents avec sens et actions, boucles cadencées, PPO.' },
    { title: 'Graphes', body: 'Réseaux de graphes sur nœuds et arêtes.' },
    { title: 'ML classique', body: 'Clustering, forêts et régression sur de simples tables.' },
    { title: 'Fine-tuning', body: 'Adaptateurs comme LoRA sur des modèles existants.' },
    { title: 'Déploiement', body: 'Quantification, binaires natifs, service.' },
    { title: 'Neurones à impulsions', body: 'Neurones biologiques avec de vraies unités physiques.' },
    { title: 'Évolution et recherche', body: 'Entraînement par populations et recherche d’hyperparamètres.' },
  ],
  errorsTitle: 'Des erreurs écrites pour les humains',
  errorsSub:
    'Le compilateur explique ce qui ne va pas, pourquoi, et comment réparer — en phrases simples, avec votre code souligné.',
  statusTitle: 'Où en est Galva',
  statusSub:
    'Galva est construit en public. Cette page n’exagère jamais : une fonctionnalité est disponible, en construction ou planifiée — et rien d’autre n’est prétendu.',
  statusAvailable: 'Disponible',
  statusBuilding: 'En construction',
  statusPlanned: 'Planifié',
  milestones: [
    { id: 'M0', title: 'Fondations, CI et ce site', state: 'done' },
    { id: 'M1', title: 'Syntaxe : lexer, parser, check et fmt', state: 'done' },
    { id: 'M2', title: 'Vérification statique : noms, types, formes, none, unités', state: 'building' },
    { id: 'M3', title: 'Interpréteur de référence — MNIST à 95,88 %', state: 'done' },
    { id: 'M4', title: 'Bibliothèque standard : couches, attention, train', state: 'building' },
    { id: 'M5', title: 'Compilateur CPU natif — identique à l’interpréteur', state: 'done' },
    { id: 'M6', title: 'Backend CUDA', state: 'planned' },
    { id: 'M7', title: 'Débogueur d’apprentissage', state: 'planned' },
    { id: 'M8', title: 'Outillage éditeur', state: 'planned' },
    { id: 'M9', title: 'Calcul inspiré du cerveau', state: 'planned' },
    { id: 'M10', title: 'Modalités et déploiement', state: 'planned' },
    { id: 'M11', title: 'Grands modèles multi-GPU', state: 'planned' },
  ],
  ctaTitle: 'Suivez la construction',
  ctaSub:
    'Galva est open source et conçu en public — chaque étape arrive dans le dépôt au fur et à mesure.',
  ctaButton: 'Suivre le dépôt',
  footerCreator: 'Créé par Moussa Ball',
  footerLicense: 'Open source sous Apache-2.0 OU MIT',
};
