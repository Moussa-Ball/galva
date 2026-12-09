// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { readFileSync, existsSync } from 'node:fs';

const galvaInk = JSON.parse(readFileSync(new URL('./src/styles/galva-ink.json', import.meta.url), 'utf8'));
// The Galva grammar is shared with the VS Code extension (AGENTS.md §8).
const grammarUrl = new URL('../editors/vscode/syntaxes/galva.tmLanguage.json', import.meta.url);
const galvaGrammar = existsSync(grammarUrl) ? [JSON.parse(readFileSync(grammarUrl, 'utf8'))] : [];

// The Galva website: a custom landing page plus Starlight documentation,
// in English and French. Both languages ship in every change — project rule.
export default defineConfig({
  site: 'https://galva-lang.dev',
  integrations: [
    starlight({
      title: 'Galva',
      description:
        'Galva is an open-source programming language for artificial intelligence — native speed, named tensor axes, honest error messages.',
      logo: {
        light: './src/assets/mark-light.svg',
        dark: './src/assets/spark.svg',
        alt: 'Galva',
      },
      favicon: '/favicon.svg',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/Moussa-Ball/galva',
        },
      ],
      editLink: {
        baseUrl: 'https://github.com/Moussa-Ball/galva/edit/main/website/',
      },
      defaultLocale: 'root',
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      sidebar: [
        {
          label: 'Start here',
          translations: { fr: 'Commencer' },
          items: [
            {
              label: 'What is Galva?',
              translations: { fr: 'Qu’est-ce que Galva ?' },
              slug: 'getting-started/what-is-galva',
            },
            {
              label: 'Installation',
              slug: 'getting-started/installation',
            },
            {
              label: 'Your first model',
              translations: { fr: 'Votre premier modèle' },
              slug: 'getting-started/first-model',
            },
          ],
        },
        {
          label: 'The Academy',
          translations: { fr: "L'Académie" },
          items: [
            {
              label: 'The path',
              translations: { fr: 'Le parcours' },
              slug: 'academy',
            },
            {
              label: '0 — The spark',
              translations: { fr: "0 — L'étincelle" },
              items: [
                {
                  label: 'The first spark',
                  translations: { fr: 'La première étincelle' },
                  slug: 'academy/spark/first-spark',
                },
                {
                  label: 'Labeled boxes',
                  translations: { fr: 'Les boîtes étiquetées' },
                  slug: 'academy/spark/labeled-boxes',
                },
                {
                  label: 'The tireless loop',
                  translations: { fr: 'La boucle infatigable' },
                  slug: 'academy/spark/tireless-loop',
                },
                {
                  label: 'Building machines',
                  translations: { fr: 'Construire des machines' },
                  slug: 'academy/spark/building-machines',
                },
                {
                  label: 'Decisions',
                  translations: { fr: 'Les décisions' },
                  slug: 'academy/spark/decisions',
                },
              ],
            },
            {
              label: '1 — The current',
              translations: { fr: '1 — Le courant' },
              items: [
                {
                  label: 'Everything becomes numbers',
                  translations: { fr: 'Tout devient nombres' },
                  slug: 'academy/current/everything-becomes-numbers',
                },
                {
                  label: 'Axes are names',
                  translations: { fr: 'Les axes sont des noms' },
                  slug: 'academy/current/axes-are-names',
                },
                {
                  label: 'The dot: the atom of AI',
                  translations: { fr: "Le dot : l'atome de l'IA" },
                  slug: 'academy/current/the-dot',
                },
              ],
            },
            {
              label: '2 — The learning machine',
              translations: { fr: '2 — La machine qui apprend' },
              items: [
                {
                  label: 'One dial',
                  translations: { fr: 'Un seul cadran' },
                  slug: 'academy/learning/one-dial',
                },
                {
                  label: 'XOR: the first real network',
                  translations: { fr: "XOR : le premier vrai réseau" },
                  slug: 'academy/learning/xor',
                },
                {
                  label: 'Anatomy of a training loop',
                  translations: { fr: "Anatomie d'une boucle d'entraînement" },
                  slug: 'academy/learning/anatomy',
                },
              ],
            },
            {
              label: '3 — The architecture zoo',
              translations: { fr: '3 — Le zoo des architectures' },
              items: [
                {
                  label: 'The neuron',
                  translations: { fr: 'Le neurone' },
                  slug: 'academy/zoo/neuron',
                },
                {
                  label: 'Depth: why stacking works',
                  translations: { fr: 'La profondeur : pourquoi empiler marche' },
                  slug: 'academy/zoo/depth',
                },
                {
                  label: 'Embeddings: the map of meanings',
                  translations: { fr: 'Embeddings : la carte des sens' },
                  slug: 'academy/zoo/embeddings',
                },
                {
                  label: 'Attention: the spotlight',
                  translations: { fr: "L'attention : le projecteur" },
                  slug: 'academy/zoo/attention',
                },
                {
                  label: 'The transformer, assembled',
                  translations: { fr: 'Le transformer, assemblé' },
                  slug: 'academy/zoo/transformer',
                },
                {
                  label: 'Convolution: the sliding stencil',
                  translations: { fr: 'La convolution : le pochoir glissant' },
                  slug: 'academy/zoo/convolution',
                },
                {
                  label: 'Diffusion: sculpting noise',
                  translations: { fr: 'La diffusion : sculpter le bruit' },
                  slug: 'academy/zoo/diffusion',
                },
                {
                  label: 'Memory: recurrence and state',
                  translations: { fr: 'La mémoire : récurrence et état' },
                  slug: 'academy/zoo/memory',
                },
                {
                  label: 'Mixture of experts',
                  translations: { fr: "Le mélange d'experts" },
                  slug: 'academy/zoo/experts',
                },
                {
                  label: 'Spiking networks: the brain itself',
                  translations: { fr: 'Les réseaux à impulsions : le cerveau même' },
                  slug: 'academy/zoo/spiking',
                },
                {
                  label: 'Reinforcement: learning from consequences',
                  translations: { fr: 'Le renforcement : apprendre des conséquences' },
                  slug: 'academy/zoo/reinforcement',
                },
              ],
            },
            {
              label: '4 — Mastery',
              translations: { fr: '4 — La maîtrise' },
              items: [
                {
                  label: 'The design space',
                  translations: { fr: "L'espace des possibles" },
                  slug: 'academy/mastery/design-space',
                },
                {
                  label: 'Debugging learning',
                  translations: { fr: "Déboguer l'apprentissage" },
                  slug: 'academy/mastery/debugging-learning',
                },
                {
                  label: 'Inventing an architecture',
                  translations: { fr: 'Inventer une architecture' },
                  slug: 'academy/mastery/inventing',
                },
              ],
            },
          ],
        },
        {
          label: 'The language',
          translations: { fr: 'Le langage' },
          items: [
            {
              label: 'The three rules',
              translations: { fr: 'Les trois règles' },
              slug: 'language/three-rules',
            },
            {
              label: 'Tensors with named axes',
              translations: { fr: 'Tenseurs à axes nommés' },
              slug: 'language/named-axes',
            },
            {
              label: 'Functions and closures',
              translations: { fr: 'Fonctions et closures' },
              slug: 'language/functions-and-closures',
            },
            {
              label: 'Layers and models',
              translations: { fr: 'Couches et modèles' },
              slug: 'language/layers-and-models',
            },
            {
              label: 'Error messages',
              translations: { fr: 'Messages d’erreur' },
              slug: 'language/error-messages',
            },
          ],
        },
        {
          label: 'Project',
          translations: { fr: 'Projet' },
          items: [
            {
              label: 'Roadmap and status',
              translations: { fr: 'Feuille de route et état' },
              slug: 'roadmap/status',
            },
            {
              label: 'Contributing',
              translations: { fr: 'Contribuer' },
              slug: 'roadmap/contributing',
            },
          ],
        },
      ],
      customCss: ['./src/styles/custom.css'],
      components: {
        SiteTitle: './src/components/docs/SiteTitle.astro',
        ThemeSelect: './src/components/docs/ThemeSelect.astro',
        ThemeProvider: './src/components/docs/ThemeProvider.astro',
        LanguageSelect: './src/components/docs/LanguageSelect.astro',
        Search: './src/components/docs/Search.astro',
      },
      expressiveCode: {
        themes: [galvaInk, 'github-light'],
        shiki: { langs: galvaGrammar },
        styleOverrides: {
          borderRadius: '12px',
          borderColor: ({ theme }) => (theme.type === 'dark' ? '#1c1c20' : '#e4e4e7'),
          codeFontFamily: "'Geist Mono Variable', ui-monospace, Menlo, monospace",
          codeFontSize: '0.84rem',
          codeLineHeight: '1.75',
          codePaddingBlock: '1.1rem',
          codePaddingInline: '1.25rem',
          uiFontFamily: "'Geist Variable', system-ui, sans-serif",
          frames: {
            shadowColor: 'transparent',
            editorTabBarBackground: ({ theme }) => (theme.type === 'dark' ? '#0f0f12' : '#f4f4f5'),
            terminalTitlebarBackground: ({ theme }) => (theme.type === 'dark' ? '#0f0f12' : '#f4f4f5'),
            terminalBackground: ({ theme }) => (theme.type === 'dark' ? '#050506' : '#ffffff'),
            editorActiveTabIndicatorTopColor: ({ theme }) => (theme.type === 'dark' ? '#d4ff3f' : '#4d6b00'),
            frameBoxShadowCssValue: 'none',
          },
        },
      },
    }),
  ],
});
