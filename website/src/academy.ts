// The Academy curriculum — the single source of truth for the path, its
// parts and its lessons, in both languages. Ordering matters: the Academy
// is a narrative, followed from the first spark onwards.

export interface LessonMeta {
  slug: string; // collection entry id, e.g. 'spark/first-spark'
  titleEn: string;
  titleFr: string;
}

export interface PartMeta {
  index: number; // 0-based part number
  id: string;
  titleEn: string;
  titleFr: string;
  taglineEn: string;
  taglineFr: string;
  lessons: LessonMeta[];
}

export const curriculum: PartMeta[] = [
  {
    index: 0,
    id: 'spark',
    titleEn: 'The spark',
    titleFr: 'L’étincelle',
    taglineEn: 'Programming itself, from absolute zero',
    taglineFr: 'La programmation elle-même, depuis zéro absolu',
    lessons: [
      { slug: 'spark/first-spark', titleEn: 'The first spark', titleFr: 'La première étincelle' },
      { slug: 'spark/labeled-boxes', titleEn: 'Labeled boxes', titleFr: 'Les boîtes étiquetées' },
      { slug: 'spark/tireless-loop', titleEn: 'The tireless loop', titleFr: 'La boucle inlassable' },
      { slug: 'spark/building-machines', titleEn: 'Building machines', titleFr: 'Construire des machines' },
      { slug: 'spark/decisions', titleEn: 'Decisions', titleFr: 'Les décisions' },
    ],
  },
  {
    index: 1,
    id: 'current',
    titleEn: 'The current',
    titleFr: 'Le courant',
    taglineEn: 'How the world becomes numbers — tensors',
    taglineFr: 'Comment le monde devient des nombres — les tenseurs',
    lessons: [
      { slug: 'current/everything-becomes-numbers', titleEn: 'Everything becomes numbers', titleFr: 'Tout devient nombres' },
      { slug: 'current/axes-are-names', titleEn: 'Axes are names', titleFr: 'Les axes sont des noms' },
      { slug: 'current/the-dot', titleEn: 'The dot: the atom of AI', titleFr: 'Le produit scalaire : l’atome de l’IA' },
    ],
  },
  {
    index: 2,
    id: 'learning',
    titleEn: 'The learning machine',
    titleFr: 'La machine qui apprend',
    taglineEn: 'How a machine adjusts itself — the whole secret of AI',
    taglineFr: 'Comment une machine s’ajuste elle-même — tout le secret de l’IA',
    lessons: [
      { slug: 'learning/one-dial', titleEn: 'One dial', titleFr: 'Un cadran' },
      { slug: 'learning/xor', titleEn: 'XOR: the first real network', titleFr: 'XOR : le premier vrai réseau' },
      { slug: 'learning/anatomy', titleEn: 'Anatomy of a training loop', titleFr: 'Anatomie d’une boucle d’entraînement' },
    ],
  },
  {
    index: 3,
    id: 'zoo',
    titleEn: 'The zoo',
    titleFr: 'Le zoo',
    taglineEn: 'Every architecture, understood from the inside',
    taglineFr: 'Chaque architecture, comprise de l’intérieur',
    lessons: [
      { slug: 'zoo/neuron', titleEn: 'The neuron', titleFr: 'Le neurone' },
      { slug: 'zoo/depth', titleEn: 'Depth', titleFr: 'La profondeur' },
      { slug: 'zoo/embeddings', titleEn: 'Embeddings', titleFr: 'Les plongements' },
      { slug: 'zoo/convolution', titleEn: 'Convolution', titleFr: 'La convolution' },
      { slug: 'zoo/attention', titleEn: 'Attention', titleFr: 'L’attention' },
      { slug: 'zoo/transformer', titleEn: 'The transformer', titleFr: 'Le transformer' },
      { slug: 'zoo/diffusion', titleEn: 'Diffusion', titleFr: 'La diffusion' },
      { slug: 'zoo/experts', titleEn: 'Mixture of experts', titleFr: 'Le mélange d’experts' },
      { slug: 'zoo/memory', titleEn: 'Memory', titleFr: 'La mémoire' },
      { slug: 'zoo/reinforcement', titleEn: 'Reinforcement', titleFr: 'Le renforcement' },
      { slug: 'zoo/spiking', titleEn: 'Spiking neurons', titleFr: 'Les neurones à impulsion' },
    ],
  },
  {
    index: 4,
    id: 'mastery',
    titleEn: 'Mastery',
    titleFr: 'La maîtrise',
    taglineEn: 'From understanding to invention',
    taglineFr: 'De la compréhension à l’invention',
    lessons: [
      { slug: 'mastery/design-space', titleEn: 'The design space', titleFr: 'L’espace de conception' },
      { slug: 'mastery/inventing', titleEn: 'Inventing architectures', titleFr: 'Inventer des architectures' },
      { slug: 'mastery/debugging-learning', titleEn: 'Debugging learning', titleFr: 'Déboguer l’apprentissage' },
    ],
  },
];

export const allLessons: LessonMeta[] = curriculum.flatMap((p) => p.lessons);

export function neighbors(slug: string): { prev?: LessonMeta; next?: LessonMeta } {
  const i = allLessons.findIndex((l) => l.slug === slug);
  return {
    prev: i > 0 ? allLessons[i - 1] : undefined,
    next: i >= 0 && i < allLessons.length - 1 ? allLessons[i + 1] : undefined,
  };
}

export function positionOf(slug: string): { part: PartMeta; indexInPart: number; overall: number } | undefined {
  let overall = 0;
  for (const part of curriculum) {
    const i = part.lessons.findIndex((l) => l.slug === slug);
    if (i >= 0) return { part, indexInPart: i, overall: overall + i };
    overall += part.lessons.length;
  }
  return undefined;
}

export const totalLessons = allLessons.length;
