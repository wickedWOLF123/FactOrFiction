/** Example messages for the home page. Demo mode has a recorded run for each (api/recorded). */
export interface Example {
  slug: string
  label: string
  text: string
}

export const EXAMPLES: Example[] = [
  {
    slug: 'titanic',
    label: 'Titanic survivors',
    text: 'The Titanic sank in 1912 after hitting an iceberg. No one survived the sinking.',
  },
  {
    slug: 'vaccines',
    label: 'Vaccines and autism',
    text: 'Vaccines cause autism. The 1998 study that first claimed this link was later retracted by The Lancet.',
  },
  {
    slug: 'honey',
    label: 'Honey never spoils',
    text: 'Honey never spoils! Archaeologists have found pots of honey in ancient Egyptian tombs that were still edible. Honestly, honey is the best sweetener ever.',
  },
  {
    slug: 'opinion',
    label: 'Just an opinion',
    text: 'Pineapple on pizza is disgusting and anyone who likes it has no taste.',
  },
]

const normalize = (text: string) => text.trim().replace(/\s+/g, ' ').toLowerCase()

/** The example with exactly this text (ignoring case and spacing), if any. */
export function findExample(text: string): Example | undefined {
  return EXAMPLES.find((ex) => normalize(ex.text) === normalize(text))
}
