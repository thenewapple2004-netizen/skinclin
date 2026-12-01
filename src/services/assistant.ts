// The AI assistant.
// Live mode (EXPO_PUBLIC_GEMINI_API_KEY set): Gemini through LangChain, grounded in textbook
// passages retrieved from the downloaded knowledge base (see llm/ and rag/).
// Demo mode (no key): short rule-based answers from local knowledge, never with book references.

import { conditionInfo } from '@/data/conditions';
import type { ChatMessage, Scan } from '@/types';
import { newId } from '@/utils';
import { isDemoResult } from './analysis';
import { supabase } from '@/lib/supabase';
import { hasSkinHealth } from './hybrid/router';
import { AssistantError, generate, geminiConfigured, runAssistant, setAccessTokenProvider } from './llm/models';
import { emergencyAnswer } from './llm/pipeline';
import type { ScanContext } from './llm/prompt';
import { retrievePassages } from './rag/store';

export { AssistantError };

// With the Gemini proxy configured, the user's Supabase session token is what authorises requests.
setAccessTokenProvider(async () => (await supabase?.auth.getSession())?.data.session?.access_token ?? null);
export const assistantLive = geminiConfigured;

export function suggestedPrompts(scan?: Scan): string[] {
  if (!scan || !hasSkinHealth(scan)) {
    return ['How do I take a good skin photo?', 'What are the ABCDE signs of melanoma?', 'How can I protect my skin from the sun?', 'What helps dry, itchy skin?'];
  }
  return ['Explain my result in simple words', 'Why did the AI highlight this area?', 'What treatments are usually recommended?', 'When should I see a doctor?'];
}

export function userMessage(text: string): ChatMessage {
  return { id: newId(), role: 'user', createdAt: Date.now(), text };
}

const assistantMessage = (partial: Omit<ChatMessage, 'id' | 'role' | 'createdAt'>): ChatMessage => ({
  id: newId(),
  role: 'assistant',
  createdAt: Date.now(),
  ...partial,
});

const scanContext = (scan: Scan): ScanContext => ({
  predictions: scan.predictions,
  bodyArea: scan.bodyArea,
  quality: scan.quality,
  simulated: isDemoResult(scan),
});

export async function askAssistant(question: string, scan: Scan | undefined, history: ChatMessage[]): Promise<ChatMessage> {
  // Emergencies are handled locally in both modes, before anything is sent anywhere.
  const emergency = emergencyAnswer(question);
  if (emergency) return assistantMessage(emergency);

  if (!geminiConfigured) return demoAnswer(question, scan);

  const out = await runAssistant({ retrieve: retrievePassages, generate }, { question, scan: scan && hasSkinHealth(scan) ? scanContext(scan) : undefined, history });
  return assistantMessage(out);
}

// ───────────────────────────── demo mode ─────────────────────────────

async function demoAnswer(question: string, scan?: Scan): Promise<ChatMessage> {
  await new Promise((r) => setTimeout(r, 900 + Math.random() * 500));
  const q = question.toLowerCase();

  if (!scan || !hasSkinHealth(scan)) {
    if (q.includes('abcde') || q.includes('melanoma')) {
      const info = conditionInfo('Melanoma / Nevi / Moles');
      return assistantMessage({ text: info.differential ?? info.summary });
    }
    if (q.includes('photo') || q.includes('picture')) {
      return assistantMessage({
        text: 'For the most reliable analysis:',
        bullets: ['Use bright, even daylight and avoid flash glare', 'Hold the phone 10–15 cm from the skin, parallel to it', 'Keep the area centred and in focus', 'Remove creams or makeup beforehand'],
      });
    }
    return assistantMessage({
      text: 'Run a scan first and I can explain your result, compare similar conditions and outline commonly used treatments. Meanwhile, daily broad-spectrum SPF 30+ and a fragrance-free moisturiser suit most skin types.',
    });
  }

  const top = scan.predictions[0];
  const info = conditionInfo(top.label);
  const pct = Math.round(top.confidence * 100);

  if (q.includes('why') || q.includes('highlight') || q.includes('heatmap')) {
    return assistantMessage({
      text: `The heatmap shows which regions of the photo most influenced the ${pct}% match with ${info.label}. What the model focused on:`,
      bullets: scan.features.map((f) => (f.weight === undefined ? f.feature : `${f.feature}: ${Math.round(f.weight * 100)}%`)),
    });
  }
  if (q.includes('treat') || q.includes('medic') || q.includes('cream') || q.includes('cure')) {
    return assistantMessage({
      text: info.medications.length ? `For ${info.label}, these are commonly used approaches:` : `${info.label} needs an in-person assessment before any treatment is chosen. Until then:`,
      bullets: info.care,
      medications: info.medications,
    });
  }
  if (q.includes('differ') || q.includes(' vs') || q.includes('compare')) {
    return assistantMessage({ text: info.differential ?? `I don't have a side-by-side comparison for ${info.label} yet. ${info.summary}` });
  }
  return assistantMessage({ text: `Your scan shows a ${pct}% match with ${info.label}. ${info.summary}`, bullets: info.care });
}
