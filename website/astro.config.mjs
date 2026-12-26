// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import mdx from '@astrojs/mdx';
import { readFileSync, existsSync } from 'node:fs';

const galvaInk = JSON.parse(readFileSync(new URL('./src/styles/galva-ink.json', import.meta.url), 'utf8'));
// The Galva grammar is shared with the VS Code extension (AGENTS.md §8).
const grammarUrl = new URL('../editors/vscode/syntaxes/galva.tmLanguage.json', import.meta.url);
const galvaGrammar = existsSync(grammarUrl) ? [JSON.parse(readFileSync(grammarUrl, 'utf8'))] : [];

// The Galva website: a custom landing page plus Starlight documentation,
// in English and French. Both languages ship in every change — project rule.
export default defineConfig({
  site: 'https://galva-lang.dev',
  markdown: {
    shikiConfig: {
      theme: galvaInk,
      langs: galvaGrammar,
    },
  },
  integrations: [
    sitemap(),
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
              label: 'Data sources',
              translations: { fr: 'Sources de données' },
              slug: 'language/data-sources',
            },
            {
              label: 'Training',
              translations: { fr: 'Entraînement' },
              slug: 'language/training',
            },
            {
              label: 'Error messages',
              translations: { fr: 'Messages d’erreur' },
              slug: 'language/error-messages',
            },
            {
              label: 'Debugging learning',
              translations: { fr: 'Déboguer l’apprentissage' },
              slug: 'language/debugging-learning',
            },
            {
              label: 'Spiking neurons',
              translations: { fr: 'Neurones à impulsions' },
              slug: 'language/spiking-neurons',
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
    mdx(),
  ],
});
