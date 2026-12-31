export interface Presentation {
  title: string
  authors: string
  venue: string
  location?: string
  year: number
}

/** Oral presentations presented by Adam Cseresznye */
export const conferenceTalks: Presentation[] = [
  {
    title: 'Persistent organic pollutants in cord plasma in a Flemish birth cohort',
    authors:
      'Cseresznye A, Den Ouden F, Engelen L, Maris E, Poma G, Peró Gascón R, Vich Vila A, Derrien M, Hemeryck LY, De Paepe E, De Boevre M, Raes J, De Saeger S, Nawrot TS, Vanhaecke L, Covaci A',
    venue: 'Dioxin',
    location: 'Singapore',
    year: 2024,
  },
  {
    title:
      'Serum Levels of Persistent Organic Pollutants in the Flemish Gut Flora Project Cohort',
    authors:
      'Cseresznye A, Den Ouden F, Engelen L, Bombeke J, Poma G, McGrath TJ, Peró Gascón R, Falony G, De Paepe E, Hemeryck LY, Nawrot TS, Raes J, Vanhaecke L, De Saeger S, De Boevre M, Covaci A',
    venue: 'Dioxin',
    location: 'Maastricht, the Netherlands',
    year: 2023,
  },
  {
    title:
      'HBM4EU E-waste study: persistent organic pollutants in e-waste recycling workers in the European Union',
    authors:
      'Cseresznye A, Cleys P, Poma G, Ait Bamai Y, Hardy E, Scheepers P, Viegas S, Porras S, Santonen T, Duca RC, Covaci A, HBM4EU E-Waste study group',
    venue: 'ISBM-12',
    location: 'Porto, Portugal',
    year: 2023,
  },
]

/** Oral presentations co-authored with colleagues */
export const coauthoredTalks: Presentation[] = [
  {
    title:
      'A validated single-tube dual-extraction platform for combined placental metabolomics and lipidomics to investigate in utero exposures',
    authors:
      'De Paepe E, Cseresznye A, Hemeryck L, De Troyer T, Vynck M, Peró Gascón R, De Saeger S, Nawrot T, Covaci A, Vanhaecke L',
    venue: 'Benelux Metabolomics Days',
    location: 'Antwerp, Belgium',
    year: 2026,
  },
  {
    title:
      'Assessment of e-waste occupational exposure to PCBs and PBDEs using settled dust and silicone wristbands analysis',
    authors:
      'Hardy E, Cseresznye A, Scheepers PTJ, Torres Toda M, Ait Bamai Y, Porras SP, Viegas S, Santonen T, Covaci A, van Nieuwenhuyse A, Duca RC',
    venue: 'Dioxin',
    location: 'Maastricht, the Netherlands',
    year: 2023,
  },
  {
    title:
      'Assessment of silicone wristbands for monitoring personal exposure to chlorinated paraffins (C8-36): a pilot study',
    authors:
      'Yin S, McGrath TJ, Cseresznye A, Bombeke J, Poma G, Covaci A',
    venue: 'Dioxin',
    location: 'Maastricht, the Netherlands',
    year: 2023,
  },
]

export const posterPresentations: Presentation[] = [
  {
    title:
      'The Flemish Exposome Project FLEXiGUT: Unraveling the impact of environmental and dietary contaminants on gut microbiome composition and inflammation',
    authors:
      'Peró Gascón R, Maris E, Cseresznye A, Den Ouden F, Engelen L, Van Pee T, Vangeenderhuysen P, Hemeryck LY, De Paepe E, Vich Vila A, Derrien M, Poma G, De Boevre M, Nawrot TS, Raes J, Covaci A, Vanhaecke L, De Saeger S',
    venue: 'Global Exposome Summit',
    location: 'Sitges, Spain',
    year: 2026,
  },
  {
    title:
      'FLEXiGUT: life-course impact of dietary and environmental exposure on chronic low-grade gut inflammation',
    authors:
      'Den Ouden F, Cseresznye A, Engelen L, Maris E, Peró Gascón R, Hemeryck LY, De Paepe E, Vich Vila A, Moossavi S, Derrien M, Poma G, De Boevre M, Nawrot TS, Raes J, Vanhaecke L, De Saeger S, Covaci A',
    venue: 'Inflammation Research Day',
    location: 'University of Antwerp, Antwerp, Belgium',
    year: 2024,
  },
  {
    title:
      'FLEXiGUT: investigating the importance of the exposome in the development and progression of chronic low-grade gut inflammation',
    authors:
      'Peró Gascón R, Maris E, Cseresznye A, Den Ouden F, Engelen L, Hemeryck LY, De Paepe E, Vich Vila A, Moossavi S, Derrien M, Poma G, De Boevre M, Nawrot TS, Raes J, Covaci A, Vanhaecke L, De Saeger S',
    venue: 'Benelux Metabolomics Days',
    location: 'Utrecht, the Netherlands',
    year: 2023,
  },
  {
    title:
      'Chlorinated paraffins in seaweed chips – First insights using High-Resolution Mass Spectrometry',
    authors:
      'Macan Schönleben A, McGrath T, Yin S, Cseresznye A, van Nuijs A, Poma G, Covaci A',
    venue: 'Dioxin',
    location: 'Maastricht, the Netherlands',
    year: 2023,
  },
  {
    title:
      'The APOE ε4 allele differentially influences plasma bioactive lipids in soldiers with mild TBI and PTSD',
    authors:
      'Nkiliza A, Huguenard C, Cseresznye A, Darcey T, Bachmeier C, Evans JE, Keegan AP, Mullan M, Crawford F, Abdullah L',
    venue: 'AAIC',
    year: 2020,
  },
  {
    title:
      'APOE4-dependent and independent changes in acylcarnitines indicate lipid metabolic changes early on in Alzheimer’s disease',
    authors:
      'Huguenard C, Cseresznye A, Darcey T, Bachmeier C, Evans JE, Luis C, Keegan AP, Mullan M, Crawford F, Abdullah L',
    venue: 'AAIC',
    year: 2020,
  },
  {
    title:
      'LC/MS/HRMS analysis of short to very long chain free fatty acids following charge reversal chemical derivatization',
    authors:
      'Cseresznye A, Huguenard C, Evans JE, Crawford F, Mullan M, Abdullah L',
    venue: 'ASMS',
    year: 2020,
  },
  {
    title:
      'Probing the mechanism of Zika infection/replication using lipidomics and proteomics analyses',
    authors:
      'Davies RG, Oberlin SD, Cseresznye A, Abdullah L, Mullan M, Crawford F, Schwarz MC, Sourisseau M, Evans JE, Evans MJ',
    venue: 'ASMS',
    year: 2020,
  },
  {
    title:
      'Targeted analysis of microglia eicosanoid species by LC/MS/HRMS using high-resolution parallel-reaction monitoring',
    authors:
      'Cseresznye A, Huguenard C, Nkiliza A, Pearson A, Evans J, Crawford F, Mullan M, Abdullah L',
    venue: 'Bioactive Lipid Conference',
    year: 2019,
  },
  {
    title: 'Pharmacokinetic study of OEA for the treatment of Gulf War illness',
    authors:
      'Nkiliza A, Huguenard C, Cseresznye A, Evans J, Raya B, Joshi U, Darcey T, Oberlin S, Crawford F, Mullan M, Abdullah L',
    venue: 'Bioactive Lipid Conference',
    year: 2019,
  },
  {
    title:
      'Nicotinamide riboside improves brain bioenergetics and reduces brain neuroinflammation in mouse model of Gulf War illness',
    authors:
      'Evans J, Joshi U, Oberlin S, Cseresznye A, Pearson A, Langlois H, Darcey T, Huguenard C, Davis R, Keegan A, Crawford F, Mullan M, Abdullah L',
    venue: 'Bioactive Lipid Conference',
    year: 2019,
  },
  {
    title:
      'Plasma lipidomic analysis in mild TBI and PTSD identify changes in ethanolamides, acylcarnitines and other circulating lipids',
    authors:
      'Huguenard C, Cseresznye A, Oberlin S, Langlois H, Darcey T, Dretsch M, Evans J, Crawford F, Mullan M, Abdullah L',
    venue: 'Bioactive Lipid Conference',
    year: 2019,
  },
  {
    title: 'Plasma lipidomics analyses for diagnostic classification of mild TBI and PTSD',
    authors:
      'Huguenard C, Cseresznye A, Oberlin S, Langlois H, Darcey T, Dretsch M, Evans J, Crawford F, Mullan M, Abdullah L',
    venue: 'Keystone Conference',
    year: 2018,
  },
  {
    title:
      'APOE4 and altered acylcarnitine profiles implicate mitochondria-specific lipid metabolism dysfunction in preclinical Alzheimer’s disease',
    authors:
      'Abdullah L, Huguenard C, Cseresznye A, Evans J, Darcey T, Bachmeier C, Luis C, Crawford F, Mullan M',
    venue: 'Keystone Conference',
    year: 2018,
  },
  {
    title:
      'APOE4 and altered carnitine, TMAO, acylcarnitines implicate mitochondrial dysfunction in preclinical Alzheimer’s disease',
    authors:
      'Abdullah L, Huguenard C, Cseresznye A, Evans J, Darcey T, Bachmeier C, Luis C, Keegan A, Crawford F, Mullan M',
    venue: 'Keystone Conference',
    year: 2018,
  },
]
