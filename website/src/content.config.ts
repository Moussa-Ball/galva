import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

// The Academy is deliberately NOT part of the Starlight docs collection:
// the docs are a reference you search, the Academy is a narrative you follow.
// It gets its own collection, routes and layout.
const academySchema = z.object({
  title: z.string(),
  description: z.string(),
  part: z.number(),
  order: z.number(),
});

const academyLoader = (base: string) =>
  glob({ pattern: '**/*.{md,mdx}', base });

export const collections = {
  docs: defineCollection({ loader: docsLoader(), schema: docsSchema() }),
  academyEn: defineCollection({
    loader: academyLoader('./src/content/academy-en'),
    schema: academySchema,
  }),
  academyFr: defineCollection({
    loader: academyLoader('./src/content/academy-fr'),
    schema: academySchema,
  }),
};
