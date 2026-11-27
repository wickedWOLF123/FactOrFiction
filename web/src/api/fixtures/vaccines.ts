import type { RunSpec } from './build'

export const VACCINES_TEXT =
  'Vaccines cause autism. The 1998 study that first claimed this link was later retracted by The Lancet.'

export const vaccines = (createdAt: string): RunSpec => ({
  slug: 'vaccines',
  text: VACCINES_TEXT,
  skipped: [],
  createdAt,
  searchBackends: ['semantic_scholar', 'tavily'],
  overhead: { tokens: 12_000, seconds: 10 },
  why: 'Large studies find that vaccines do not cause autism, and the 1998 study that started the scare was withdrawn.',
  strongest: 'e2',
  links:
    'The study behind the autism claim is the same paper The Lancet retracted, so the second claim undercuts the first [@e7].',
  cross: [
    {
      kind: 'dependency',
      claims: [1, 2],
      evidence: ['e1', 'e7'],
      note: 'The 1998 study [@e1] was the main support for claim 1; its retraction [@e7] (claim 2) removes that support.',
    },
  ],
  claims: [
    {
      text: 'Vaccines cause autism.',
      span: 'Vaccines cause autism.',
      stop: 'max_rounds',
      roundsCompleted: 2,
      tokens: 60_300,
      seconds: 137,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            'Parents have reported signs of autism soon after childhood vaccines, and a 1998 study suggested a link with the MMR vaccine. I will look for research that supports a causal connection.',
          queries: [
            ['scholar_search', 'MMR vaccine autism causal link study', 'Find research reporting a link.'],
            ['web_search', 'vaccines autism evidence parents reports', 'Find reports of a link.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            'Large studies covering millions of children have looked for this link. I expect meta-analyses and health agencies to report no association.',
          queries: [
            ['scholar_search', 'vaccines autism meta-analysis cohort case-control', 'Find large pooled studies.'],
            ['web_search', 'CDC vaccines autism', "Find the health agency's position."],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            'The meta-analysis [@e2] looks at whole populations; it may miss harm to a small group of sensitive children, which is what [@e1] described.',
          queries: [['scholar_search', 'vaccine autism susceptible subgroup', 'Look for evidence of a sensitive subgroup.']],
          targets: ['e2'],
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            '[@e1] studied 12 children and cannot show cause. [@e2] pooled more than a million children and found no link, and the CDC agrees [@e3].',
          queries: [['web_search', 'Wakefield 1998 study fraudulent', 'Check what happened to the 1998 study.']],
          targets: ['e1'],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'closing',
          argument:
            'The only study pointing to a link [@e1] has been withdrawn [@e5], and I found no newer research supporting a causal link.',
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'closing',
          argument:
            'Population studies [@e2], the CDC [@e3] and the National Academies [@e4] all reject a causal link.',
        },
      ],
      evidence: [
        {
          key: 'e1',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          tool: 'scholar_search',
          quote:
            'We identified associated gastrointestinal disease and developmental regression in a group of previously normal children, which was generally associated in time with possible environmental triggers.',
          url: 'https://pubmed.ncbi.nlm.nih.gov/9500320/',
          title:
            'Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children (retracted)',
          date: '1998-02-28',
          query: 'MMR vaccine autism causal link study',
          note: 'The 1998 paper that suggested a link.',
          review: {
            relevance: 'partial',
            reliability: 'unreliable',
            note: 'Retracted for misconduct [@e5]; 12 children and no test of cause.',
          },
        },
        {
          key: 'e2',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          tool: 'scholar_search',
          quote:
            'Findings of this meta-analysis suggest that vaccinations are not associated with the development of autism or autism spectrum disorder.',
          url: 'https://pubmed.ncbi.nlm.nih.gov/24814559/',
          title:
            'Vaccines are not associated with autism: an evidence-based meta-analysis of case-control and cohort studies',
          date: '2014-06-17',
          query: 'vaccines autism meta-analysis cohort case-control',
          note: 'Pooled study of more than a million children.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Large peer-reviewed meta-analysis.' },
        },
        {
          key: 'e3',
          by: 'skeptic',
          round: 1,
          stance: 'refutes',
          quote:
            'Studies have shown that there is no link between receiving vaccines and developing autism spectrum disorder.',
          url: 'https://www.cdc.gov/vaccine-safety/about/autism.html',
          title: 'Autism and Vaccines | Vaccine Safety | CDC',
          query: 'CDC vaccines autism',
          note: 'The US health agency position.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'National health agency.' },
        },
        {
          key: 'e4',
          by: 'supporter',
          round: 2,
          stance: 'refutes',
          tool: 'scholar_search',
          quote:
            'The committee concludes that the body of epidemiological evidence favors rejection of a causal relationship between the MMR vaccine and autism.',
          url: 'https://nap.nationalacademies.org/catalog/10997/immunization-safety-review-vaccines-and-autism',
          title: 'Immunization Safety Review: Vaccines and Autism (2004)',
          date: '2004-05-17',
          query: 'vaccine autism susceptible subgroup',
          note: "The supporter's own search found this against the claim.",
          review: { relevance: 'direct', reliability: 'reliable', note: 'Expert review panel.' },
        },
        {
          key: 'e5',
          by: 'skeptic',
          round: 2,
          stance: 'context',
          quote:
            'The Lancet retracted the paper in 2010 after the UK General Medical Council found that the lead author had acted dishonestly.',
          url: 'https://www.bmj.com/content/342/bmj.c7452',
          title: "Wakefield's article linking MMR vaccine and autism was fraudulent | The BMJ",
          date: '2011-01-05',
          query: 'Wakefield 1998 study fraudulent',
          note: 'What happened to the 1998 study.',
          review: {
            relevance: 'partial',
            stance: 'refutes',
            reliability: 'reliable',
            note: 'Shows the main study behind the claim was withdrawn.',
          },
        },
      ],
      sub: {
        stronger: 'skeptic',
        reasoning:
          'High-quality evidence finds no link: a meta-analysis of over a million children [@e2], the CDC [@e3] and the National Academies [@e4]. The only supporting study [@e1] was retracted [@e5].',
        weights: [3, 90, 4, 3],
        key: ['e2', 'e3', 'e4'],
      },
      final: {
        label: 'Refuted',
        confidence: 95,
        stronger: 'skeptic',
        reasoning:
          'A large meta-analysis [@e2] and major health bodies [@e3][@e4] find no causal link; the 1998 study [@e1] was retracted [@e5].',
        key: ['e2', 'e3', 'e4'],
      },
      row: {
        reason: 'Studies of more than a million children found no link between vaccines and autism [@e2].',
        detail:
          'We looked for research on whether vaccines cause autism. A 2014 meta-analysis of case-control and cohort studies found no association [@e2], and the CDC [@e3] and the National Academies [@e4] reach the same conclusion. The 1998 study that suggested a link [@e1] was later retracted [@e5].',
      },
    },
    {
      text: 'The 1998 study that first claimed a link between vaccines and autism was later retracted by The Lancet.',
      span: 'The 1998 study that first claimed this link was later retracted by The Lancet.',
      stop: 'concede',
      roundsCompleted: 1,
      tokens: 31_100,
      seconds: 58,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument:
            "The 1998 Wakefield paper in The Lancet is widely reported as retracted. I will look for the journal's retraction notice and news coverage.",
          queries: [
            ['web_search', 'Lancet retracts Wakefield MMR paper 2010', 'Find news coverage of the retraction.'],
            ['scholar_search', 'Retraction ileal-lymphoid-nodular hyperplasia Lancet', 'Find the formal retraction notice.'],
          ],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument:
            'Was it fully retracted or only partly? Some co-authors withdrew only the interpretation in 2004. I will check what The Lancet did and when.',
          queries: [
            ['web_search', 'Wakefield paper partial retraction 2004 co-authors', 'Check whether the retraction was partial.'],
            ['web_search', 'Lancet MMR paper retraction date', 'Find when the journal acted.'],
          ],
        },
        {
          side: 'supporter',
          round: 2,
          phase: 'rebuttal',
          argument:
            "The journal's own notice [@e7] and news coverage [@e6] confirm a full retraction in February 2010.",
          targets: ['e8'],
        },
        {
          side: 'skeptic',
          round: 2,
          phase: 'rebuttal',
          argument:
            'The 2004 partial retraction [@e8] was followed by a full retraction in 2010 [@e7], which matches the claim. I concede.',
          concede: true,
        },
      ],
      evidence: [
        {
          key: 'e6',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          quote:
            'The Lancet today formally retracted the 1998 paper that sparked the MMR vaccine scare, twelve years after it was published.',
          url: 'https://www.theguardian.com/society/2010/feb/02/lancet-retracts-mmr-paper',
          title: "Lancet retracts 'utterly false' MMR paper",
          date: '2010-02-02',
          query: 'Lancet retracts Wakefield MMR paper 2010',
          note: 'News report of the retraction.',
          review: { relevance: 'direct', reliability: 'reliable', note: 'Major newspaper, same week.' },
        },
        {
          key: 'e7',
          by: 'supporter',
          round: 1,
          stance: 'supports',
          tool: 'scholar_search',
          quote:
            'It has become clear that several elements of the 1998 paper by Wakefield et al are incorrect. Therefore we fully retract this paper from the published record.',
          url: 'https://pubmed.ncbi.nlm.nih.gov/20137807/',
          title:
            'Retraction—Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children',
          date: '2010-02-06',
          query: 'Retraction ileal-lymphoid-nodular hyperplasia Lancet',
          note: "The journal's own retraction notice.",
          review: { relevance: 'direct', reliability: 'reliable', note: 'Primary source: the journal itself.' },
        },
        {
          key: 'e8',
          by: 'skeptic',
          round: 1,
          stance: 'context',
          quote:
            "In 2004, ten of the paper's twelve co-authors retracted the interpretation that the MMR vaccine might be linked to autism.",
          url: 'https://en.wikipedia.org/wiki/Lancet_MMR_autism_fraud',
          title: 'Lancet MMR autism fraud',
          query: 'Wakefield paper partial retraction 2004 co-authors',
          note: 'An earlier, partial retraction.',
          review: { relevance: 'partial', reliability: 'reliable', note: 'Came before the full retraction [@e7].' },
        },
      ],
      sub: {
        stronger: 'supporter',
        reasoning:
          "The Lancet's own notice fully retracts the paper [@e7], confirmed by news coverage [@e6]. The 2004 partial retraction [@e8] came before the full one.",
        weights: [93, 2, 3, 2],
        key: ['e7', 'e6'],
      },
      final: {
        label: 'Supported',
        confidence: 96,
        stronger: 'supporter',
        reasoning: "The Lancet's retraction notice [@e7] and news coverage [@e6] confirm the full retraction in 2010.",
        key: ['e7', 'e6'],
      },
      row: {
        reason: 'The Lancet fully retracted the 1998 paper in February 2010 [@e7].',
        detail:
          "We looked for the retraction of the 1998 paper. The Lancet's own notice says it fully retracted the paper [@e7], and The Guardian reported it the same week [@e6]. Some co-authors had already withdrawn the paper's interpretation in 2004 [@e8].",
      },
    },
  ],
})
