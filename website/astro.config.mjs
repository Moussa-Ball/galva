// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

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
      expressiveCode: {
        themes: ['github-dark-default'],
      },
    }),
  ],
});
