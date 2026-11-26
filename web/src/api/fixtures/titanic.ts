import type { RunSpec } from './build'

export const TITANIC_TEXT =
  'The Titanic sank in 1912 after hitting an iceberg. No one survived the sinking.'

export const titanic = (createdAt: string): RunSpec => ({
  slug: 'titanic',
  text: TITANIC_TEXT,
  skipped: [],
  createdAt,
  searchBackends: ['tavily', 'wikipedia'],
  overhead: { tokens: 16_000, seconds: 9 },
  why: 'The Titanic did sink after hitting an iceberg in 1912, but about 700 people survived.',
  strongest: 'e7',
  claims: [
    {
      text: 'The Titanic sank in 1912 after hitting an iceberg.',
      span: 'The Titanic sank in 1912 after hitting an iceberg.',
      stop: 'max_rounds',
      roundsCompleted: 2,
      tokens: 61_240,
      seconds: 118,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            'The sinking of RMS Titanic in April 1912 after an iceberg collision is one of the best-documented disasters of the century. I expect encyclopedias, museums and archives to give both the year and the cause directly.',
          queries: [
            ['web_search', 'Titanic iceberg collision April 1912', 'Find a museum or archive account of the collision.'],
            ['wikipedia_search', 'Sinking of the Titanic', 'Get the date and cause of the sinking.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            "The year is probably right, but I will check whether the cause is that simple. Some accounts blame weak rivets or the ship's speed, which could make 'after hitting an iceberg' incomplete.",
          queries: [
            ['web_search', 'Titanic sinking real cause rivets', 'Find sources saying the iceberg was not the whole story.'],
            ['web_search', 'Titanic sinking date disputed', 'Check whether any source gives another year.'],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            "Two independent sources give the date and the cause in the same terms [@e1][@e2]. The rivet research [@e4] is about why the ship flooded so fast, not about whether the iceberg caused it.",
          queries: [['web_search', 'NOAA Titanic struck iceberg 1912', 'Find a government source on the sinking.']],
          targets: ['e4'],
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            'I accept the date. My point is narrower: [@e4] shows the iceberg set off a chain of failures. But the claim only says the ship sank after hitting an iceberg, which [@e1] and [@e2] support.',
          queries: [['web_search', 'Titanic sank 1913 OR 1911', 'Last check for a source giving another year.']],
          targets: ['e1'],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'closing',
          argument:
            'Every source agrees on April 1912 and on the iceberg as the cause [@e1][@e2][@e3]. Nothing gives another year.',
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'closing',
          argument:
            'I found no source disputing the year or the iceberg. The rivet research [@e4] adds detail but does not contradict the claim.',
        },
      ],
      evidence: [
        {
          key: 'e1',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          quote:
            'On the night of 14 April 1912, during her maiden voyage, Titanic hit an iceberg and sank less than three hours later, early on 15 April.',
          url: 'https://www.rmg.co.uk/stories/topics/rms-titanic-facts',
          title: 'RMS Titanic facts | Royal Museums Greenwich',
          query: 'Titanic iceberg collision April 1912',
          note: 'Gives both the date and the cause.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Museum account with the date and cause.' },
        },
        {
          key: 'e2',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          tool: 'wikipedia_search',
          quote:
            'RMS Titanic sank on 15 April 1912 in the North Atlantic Ocean, four days into her maiden voyage, after striking an iceberg.',
          url: 'https://en.wikipedia.org/wiki/Sinking_of_the_Titanic',
          title: 'Sinking of the Titanic',
          query: 'Sinking of the Titanic',
          note: 'States the date and the iceberg strike.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Matches the museum account.' },
        },
        {
          key: 'e3',
          by: 'supporter',
          round: 2,
          stance: 'supports',
          quote:
            'On April 15, 1912, the RMS Titanic struck an iceberg and sank in the North Atlantic on its maiden voyage.',
          url: 'https://www.noaa.gov/office-of-general-counsel/gc-international-section/rms-titanic-history-and-significance',
          title: 'RMS Titanic: history and significance | NOAA',
          query: 'NOAA Titanic struck iceberg 1912',
          note: 'A government source with the same date and cause.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Government source, agrees with [@e1].' },
        },
        {
          key: 'e4',
          by: 'skeptic',
          round: 1,
          stance: 'context',
          quote:
            'Weak wrought-iron rivets in the bow may have let the hull plates come apart after the collision, which would explain why the ship flooded so quickly.',
          url: 'https://www.nationalgeographic.com/history/article/titanic-rivets',
          title: 'Did weak rivets sink the Titanic?',
          query: 'Titanic sinking real cause rivets',
          note: 'Explains how fast it sank, not what started it.',
          review: { relevance: 'partial', reliability: 'reliable', note: 'About the speed of flooding; the iceberg is still the cause.' },
        },
      ],
      sub: {
        stronger: 'supporter',
        reasoning:
          'Three reliable sources give the date and the cause directly [@e1][@e2][@e3]. The rivet research [@e4] explains how quickly the ship flooded but does not contradict the claim.',
        weights: [88, 2, 4, 6],
        key: ['e1', 'e2', 'e3'],
      },
      final: {
        label: 'Supported',
        confidence: 92,
        stronger: 'supporter',
        reasoning:
          'Museum, encyclopedia and NOAA sources all say the ship struck an iceberg on 14 April 1912 and sank early on 15 April [@e1][@e2][@e3].',
        key: ['e1', 'e3'],
      },
      row: {
        reason:
          'Museum and government sources say the Titanic hit an iceberg on 14 April 1912 and sank the next morning [@e1][@e3].',
        detail:
          "We looked for the date and the cause of the sinking. Royal Museums Greenwich [@e1], Wikipedia's account of the sinking [@e2] and NOAA [@e3] all say the ship struck an iceberg late on 14 April 1912 and sank early on 15 April. Research on weak rivets [@e4] explains why it sank so fast but does not change the cause.",
      },
    },
    {
      text: 'No one survived the sinking of the Titanic.',
      span: 'No one survived the sinking.',
      stop: 'concede',
      roundsCompleted: 1,
      tokens: 48_020,
      seconds: 64,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            'Few people could have survived freezing water in the middle of the night. I will look for any source saying that everyone aboard was lost.',
          queries: [
            ['web_search', 'Titanic no survivors everyone died', 'Find a source saying no one survived.'],
            ['wikipedia_search', 'RMS Titanic', 'Check the death toll.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            'Lifeboats were launched, and I expect passenger lists and inquiry records to count hundreds of survivors.',
          queries: [
            ['web_search', 'Titanic number of survivors', 'Find the survivor count.'],
            ['wikipedia_search', 'Lifeboats of the RMS Titanic', 'Find how many people the lifeboats carried.'],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            'Every source counts hundreds of survivors [@e6][@e7][@e8]. The counts differ slightly, but none is zero. I cannot defend this claim.',
          targets: ['e7', 'e8'],
          concede: true,
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            'The survivor counts differ a little (706 against 712) but both are far above zero [@e7][@e8], and the death toll [@e6] leaves several hundred alive.',
          targets: ['e6'],
        },
      ],
      evidence: [
        {
          key: 'e6',
          by: 'supporter',
          round: 1,
          stance: 'context',
          tool: 'wikipedia_search',
          quote:
            'Of the estimated 2,224 passengers and crew aboard, more than 1,500 died, making the sinking one of the deadliest peacetime disasters at sea.',
          url: 'https://en.wikipedia.org/wiki/Titanic',
          title: 'Titanic',
          query: 'RMS Titanic',
          note: 'Gives the death toll, not the survivor count.',
          review: {
            relevance: 'partial',
            stance: 'refutes',
            reliability: 'reliable',
            note: 'More than 1,500 of about 2,224 died, so several hundred lived.',
          },
        },
        {
          key: 'e7',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          quote:
            'Only 706 people survived, most of them women and children who were picked up from the lifeboats by the Carpathia.',
          url: 'https://www.britannica.com/topic/Titanic',
          title: 'Titanic | History, Sinking, Rescue, Survivors | Britannica',
          query: 'Titanic number of survivors',
          note: 'A direct survivor count.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Direct count of survivors.' },
        },
        {
          key: 'e8',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          tool: 'wikipedia_search',
          quote: 'The lifeboats carried 712 survivors, who were taken aboard RMS Carpathia the next morning.',
          url: 'https://en.wikipedia.org/wiki/Lifeboats_of_the_RMS_Titanic',
          title: 'Lifeboats of the RMS Titanic',
          query: 'Lifeboats of the RMS Titanic',
          note: 'A second survivor count.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Close to [@e7]; the gap comes from different lists.' },
        },
      ],
      sub: {
        stronger: 'skeptic',
        reasoning:
          'Two sources give direct survivor counts of 706 [@e7] and 712 [@e8]; the small difference does not matter for a claim of zero survivors. The supporter conceded.',
        weights: [1, 95, 2, 2],
        key: ['e7', 'e8'],
      },
      final: {
        label: 'Refuted',
        confidence: 88,
        stronger: 'skeptic',
        reasoning: 'Direct survivor counts of 706 [@e7] and 712 [@e8] show that hundreds of people survived.',
        key: ['e7', 'e8'],
      },
      row: {
        reason: 'Records show about 700 people survived, rescued from the lifeboats by the Carpathia [@e7].',
        detail:
          "We looked for how many people survived. Britannica puts the number at 706 [@e7] and Wikipedia's article on the lifeboats at 712 [@e8]; the small gap comes from different passenger lists. More than 1,500 of about 2,224 people died [@e6], which leaves several hundred survivors.",
      },
    },
  ],
})
