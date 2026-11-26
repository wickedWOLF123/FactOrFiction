import { createContext, useContext } from 'react'
import type { EvidenceIndex } from './evidence'

export const EvidenceContext = createContext<EvidenceIndex>(new Map())

export const useEvidence = () => useContext(EvidenceContext)
