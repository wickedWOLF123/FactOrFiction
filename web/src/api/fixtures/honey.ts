import type { RunSpec } from './build'

export const HONEY_TEXT =
  'Honey never spoils! Archaeologists have found pots of honey in ancient Egyptian tombs that were still edible. Honestly, honey is the best sweetener ever.'

/** The Main Judge overrides the sub-judge on claim 2, so the gate sends this to review. */
export const honey = (createdAt: string): RunSpec => ({
  slug: 'honey',
  text: HONEY_TEXT,
  skipped: ['"Honestly, honey is the best sweetener ever": an opinion, not a checkable fact.'],
  createdAt,
  searchBackends: ['tavily', 'wikipedia', 'semantic_scholar'],
  overhead: { tokens: 14_000, seconds: 11 },
  why: 'Honey keeps for a very long time if it stays dry, but it can spoil, and the tomb story could not be confirmed.',
  strongest: 'e2',
  claims: [
    {
      text: 'Honey never spoils.',
      span: 'Honey never spoils!',
      stop: 'max_rounds',
      roundsCompleted: 2,
      tokens: 61_400,
      seconds: 124,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            'Honey is famous for lasting a very long time because of its low water content and acidity. I expect food-science sources to say it does not spoil.',
          queries: [
            ['web_search', 'does honey ever spoil shelf life', 'Find food-science sources on shelf life.'],
            ['scholar_search', 'honey low water activity antimicrobial shelf life', 'Find research on why honey keeps.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            "'Never' is a strong word. Honey that absorbs moisture may ferment, so I will look for conditions under which it does go bad.",
          queries: [
            ['wikipedia_search', 'Honey', 'Check what the encyclopedia says about fermentation.'],
            ['web_search', 'honey fermentation spoiled moisture', 'Find cases of honey going bad.'],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            "[@e2] and [@e3] describe honey that was stored badly. Sealed honey keeps for a very long time [@e1], which is what people mean by 'never spoils'.",
          queries: [['web_search', 'sealed honey shelf life decades', 'Find how long sealed honey keeps.']],
          targets: ['e2', 'e3'],
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            "The claim says 'never', with no conditions. [@e2] says honey ferments once moisture gets in, and even [@e1] ties the long life to dryness.",
          queries: [['scholar_search', 'osmotolerant yeast honey spoilage', 'Find research on how honey spoils.']],
          targets: ['e1'],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'closing',
          argument: 'Properly stored honey lasts for decades or longer [@e1][@e4].',
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'closing',
          argument: "Honey can ferment when moisture gets in [@e2][@e3]; 'never spoils' is too strong.",
        },
      ],
      evidence: [
        {
          key: 'e1',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          quote:
            "Honey's low water content and high acidity make it a hostile place for bacteria and other microorganisms, which is why it can keep for so long.",
          url: 'https://www.smithsonianmag.com/science-nature/the-science-behind-honeys-eternal-shelf-life-1218690/',
          title: "The Science Behind Honey's Eternal Shelf Life",
          query: 'does honey ever spoil shelf life',
          note: 'Explains why honey keeps.',
          review: { relevance: 'partial', reliability: 'reliable', note: "Explains the long shelf life but not 'never'." },
        },
        {
          key: 'e2',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          tool: 'wikipedia_search',
          quote:
            'Honey with a high water content can ferment, because yeasts are able to grow once the moisture rises above about 18 percent.',
          url: 'https://en.wikipedia.org/wiki/Honey',
          title: 'Honey',
          query: 'Honey',
          note: 'Names the condition under which honey spoils.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Directly contradicts "never".' },
        },
        {
          key: 'e3',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          quote:
            'If honey absorbs moisture from the air or is left in an open container, it can ferment and spoil.',
          url: 'https://spice.alibaba.com/spice-basics/does-honey-spoil--honey-shelf-life-facts-explained',
          title: 'Does honey spoil? Honey shelf life facts explained',
          query: 'honey fermentation spoiled moisture',
          note: 'Agrees with the encyclopedia.',
          review: { relevance: 'direct', reliability: 'unclear', note: 'Commercial blog, but agrees with [@e2].' },
        },
        {
          key: 'e4',
          by: 'supporter',
          round: 2,
          stance: 'supports',
          quote: 'Kept in a sealed container, honey can stay safe to eat for decades or longer, though it may crystallise.',
          url: 'https://www.healthline.com/nutrition/does-honey-go-bad',
          title: 'Does Honey Go Bad? What You Need to Know',
          query: 'sealed honey shelf life decades',
          note: 'Long shelf life, if sealed.',
          review: { relevance: 'partial', reliability: 'reliable', note: "Says 'decades or longer' only when sealed." },
        },
      ],
      sub: {
        stronger: 'skeptic',
        reasoning:
          "The claim is absolute, but [@e2] and [@e3] show honey can ferment if moisture gets in; even the supporter's sources [@e1][@e4] tie the long shelf life to storage.",
        weights: [18, 62, 4, 16],
        key: ['e2', 'e3'],
      },
      final: {
        label: 'Refuted',
        confidence: 78,
        stronger: 'skeptic',
        reasoning:
          "Honey lasts a very long time only when stored dry and sealed [@e1][@e4]; with moisture it can ferment [@e2], so 'never spoils' is not true as stated.",
        key: ['e2', 'e4'],
      },
      row: {
        reason: 'Honey lasts a very long time, but it can ferment if it gets damp [@e2].',
        detail:
          "We checked whether honey can spoil. Food-science sources explain that its low water content keeps germs out [@e1] and that sealed honey can last for decades [@e4]. But Wikipedia [@e2] and a food blog [@e3] say honey ferments once its moisture rises above about 18 percent, so 'never' is too strong.",
      },
    },
    {
      text: 'Archaeologists have found pots of honey in ancient Egyptian tombs that were still edible.',
      span: 'Archaeologists have found pots of honey in ancient Egyptian tombs that were still edible.',
      stop: 'max_rounds',
      roundsCompleted: 2,
      tokens: 54_486,
      seconds: 117,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            'The story of edible 3,000-year-old honey from Egyptian tombs is often repeated. I will look for accounts by archaeologists.',
          queries: [
            ['web_search', 'edible honey found Egyptian tombs archaeologists', 'Find reports of the discovery.'],
            ['wikipedia_search', 'Beekeeping in ancient Egypt', 'Find background on honey in tombs.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            'This sounds like a popular legend. I will look for a primary source: an excavation report, or a named archaeologist who tested the honey.',
          queries: [
            ['web_search', 'Egyptian tomb honey edible primary source', 'Look for the original report.'],
            ['scholar_search', 'honey residue Egyptian tomb jar analysis', 'Find lab analysis of tomb honey.'],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            '[@e7] is a forum post and only says the source is hard to find, not that the story is false. [@e6] is a respected magazine.',
          queries: [['web_search', 'Theodore Davis honey tomb jar liquid', 'Look for the archaeologist named in older retellings.']],
          targets: ['e7'],
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            '[@e6] gives no excavation or test. Being preserved is not the same as being edible.',
          queries: [['web_search', 'ancient honey tested edible laboratory', 'Check whether anyone tested it.']],
          targets: ['e6'],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'closing',
          argument: 'Several popular sources report well-preserved honey in tombs [@e6][@e8].',
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'closing',
          argument: 'No source names a tested, edible find; the story rests on retellings [@e7].',
        },
      ],
      evidence: [
        {
          key: 'e6',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          quote:
            'Modern archaeologists, excavating ancient Egyptian tombs, have often found pots of honey thousands of years old, yet still preserved.',
          url: 'https://www.smithsonianmag.com/science-nature/the-science-behind-honeys-eternal-shelf-life-1218690/',
          title: "The Science Behind Honey's Eternal Shelf Life",
          query: 'edible honey found Egyptian tombs archaeologists',
          note: 'Repeats the tomb story.',
          review: { relevance: 'direct', reliability: 'unclear', note: 'A magazine retelling; no named dig or test.' },
        },
        {
          key: 'e7',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          quote:
            'None of the accounts I have found name the tomb, the excavator or anyone who actually ate the honey; they mostly cite each other.',
          url: 'https://www.reddit.com/r/AskHistorians/',
          title: 'Was edible honey really found in Egyptian tombs? (r/AskHistorians)',
          query: 'Egyptian tomb honey edible primary source',
          note: 'Points out the missing primary source.',
          review: { relevance: 'partial', reliability: 'unclear', note: 'Forum answer; shows the source is missing, not that the story is false.' },
        },
        {
          key: 'e8',
          by: 'supporter',
          round: 2,
          stance: 'supports',
          quote: 'He described a sealed jar of honey from a tomb that was still liquid and kept its scent.',
          url: 'https://www.atlasobscura.com/foods/ancient-honey',
          title: 'The legend of 3,000-year-old honey',
          query: 'Theodore Davis honey tomb jar liquid',
          note: 'An older retelling with a named excavator.',
          review: { relevance: 'partial', reliability: 'unclear', note: "Second-hand; 'still liquid' is not 'edible'." },
        },
      ],
      sub: {
        stronger: 'skeptic',
        reasoning:
          'No primary source shows that tomb honey was tested and found edible; [@e6] and [@e8] are retellings and [@e7] notes the missing source.',
        weights: [20, 44, 30, 6],
        key: ['e7', 'e6'],
      },
      final: {
        label: 'Not Enough Evidence',
        confidence: 63,
        stronger: 'neither',
        reasoning:
          "Honey has been reported in tombs [@e6], but no source shows it was tested and found edible [@e7]. That makes the claim unproven rather than false, so I changed the sub-judge's Refuted to Not Enough Evidence.",
        key: ['e6', 'e7'],
      },
      row: {
        reason: 'The story is often repeated, but we found no first-hand report that anyone tested the honey [@e7].',
        detail:
          "We looked for a first-hand account of edible honey from an Egyptian tomb. Popular articles repeat the story [@e6][@e8], but none names an excavation report or a test of the honey, and a historians' forum points out the missing source [@e7].",
      },
    },
  ],
})
