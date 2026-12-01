import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import { router, useLocalSearchParams } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import { Alert, BackHandler, KeyboardAvoidingView, Modal, Pressable, ScrollView, StyleSheet, Text, TextInput, View, type ScrollViewInstance } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { ChatDrawer } from '@/components/chat/ChatDrawer';
import { Avatar, AssistantMessage, TypingIndicator, UserMessage } from '@/components/chat/Messages';
import { ScanImage } from '@/components/ScanImage';
import { useKeyboard } from '@/hooks/useKeyboard';
import { assistantLive, askAssistant, AssistantError, suggestedPrompts, userMessage } from '@/services/assistant';
import { hasLlmConsent, setLlmConsent } from '@/services/consent';
import { useApp } from '@/store/AppStore';
import { colors, gradients, radius, shadow } from '@/theme';
import type { ChatMessage, Scan } from '@/types';
import { formatDay, scanCode } from '@/utils';
import { hasSkinHealth, scanTitle } from '@/services/hybrid/router';

const PROMPT_ICONS = ['sparkles-outline', 'eye-outline', 'medkit-outline', 'help-buoy-outline'] as const;

export default function AssistantScreen() {
  const { scanId } = useLocalSearchParams<{ scanId?: string }>();
  const { user, scans, getScan, conversations, createConversation, loadMessages, saveMessages, renameConversation, setConversationScan, deleteConversation } = useApp();
  const insets = useSafeAreaInsets();
  const keyboard = useKeyboard();
  const scroll = useRef<ScrollViewInstance>(null);
  const skipLoad = useRef<string | null>(null);

  const [activeId, setActiveId] = useState<string | null>(null);
  /** For a new chat: undefined = latest scan, null = none, string = a chosen scan. */
  const [draftScan, setDraftScan] = useState<string | null | undefined>(undefined);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [freshId, setFreshId] = useState<string | null>(null);
  const [input, setInput] = useState('');
  const [thinking, setThinking] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [picker, setPicker] = useState(false);
  const [lastParam, setLastParam] = useState<string | undefined>(undefined);

  const activeConv = conversations.find((c) => c.id === activeId);
  const scanContextId = activeConv ? activeConv.scanId : draftScan === undefined ? scans[0]?.id : (draftScan ?? undefined);
  const scan = getScan(scanContextId);

  // "Ask AI" from a result opens the chat about that scan: the latest existing one, or a new one.
  if (scanId !== lastParam) {
    setLastParam(scanId);
    if (scanId) {
      const existing = conversations.find((c) => c.scanId === scanId);
      if (existing) setActiveId(existing.id);
      else {
        setActiveId(null);
        setDraftScan(scanId);
      }
    }
  }

  useEffect(() => {
    if (!activeId || skipLoad.current === activeId) {
      skipLoad.current = null;
      return;
    }
    let alive = true;
    loadMessages(activeId).then((m) => alive && setMessages(m));
    return () => {
      alive = false;
    };
  }, [activeId, loadMessages]);

  // keep the newest message in view, including when the keyboard opens
  useEffect(() => {
    const t = setTimeout(() => scroll.current?.scrollToEnd({ animated: true }), 120);
    return () => clearTimeout(t);
  }, [messages.length, thinking, keyboard.visible]);

  // the system back button closes the history drawer first
  useEffect(() => {
    if (!drawer) return;
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      setDrawer(false);
      return true;
    });
    return () => sub.remove();
  }, [drawer]);

  // ─────────────────────────────── actions ───────────────────────────────

  function newChat() {
    setActiveId(null);
    setMessages([]);
    setDraftScan(undefined);
    setInput('');
    setFreshId(null);
    setDrawer(false);
  }

  function openConversation(id: string) {
    setActiveId(id);
    setMessages([]);
    setFreshId(null);
    setDrawer(false);
  }

  /** Ask once, in plain words, before any question or scan summary is sent to Google. */
  function confirmDataSharing(): Promise<boolean> {
    if (!assistantLive || !user) return Promise.resolve(true);
    return hasLlmConsent(user.id).then(
      (granted) =>
        granted ||
        new Promise<boolean>((resolve) =>
          Alert.alert(
            'Send questions to Google Gemini?',
            "To answer, your question and a short summary of the selected scan result (conditions and confidence, never your photo) are sent to Google's Gemini service. You can withdraw this in Profile at any time.",
            [
              { text: 'Not now', style: 'cancel', onPress: () => resolve(false) },
              { text: 'I agree', onPress: () => setLlmConsent(user.id, true).then(() => resolve(true)) },
            ],
            { cancelable: true, onDismiss: () => resolve(false) },
          ),
        ),
    );
  }

  /** Run the assistant for `question`, given the conversation so far (without the question). */
  async function ask(convId: string, question: string, history: ChatMessage[], withQuestion: ChatMessage[], forScan: Scan | undefined) {
    setThinking(true);
    try {
      const answer = await askAssistant(question, forScan, history);
      const next = [...withQuestion, answer];
      setMessages(next);
      setFreshId(answer.id);
      await saveMessages(convId, next);
    } catch (e) {
      Alert.alert('Assistant unavailable', e instanceof AssistantError ? e.message : 'Please check your connection and try again.');
    } finally {
      setThinking(false);
    }
  }

  async function send(text: string) {
    const question = text.trim();
    if (!question || thinking) return;
    if (!(await confirmDataSharing())) return;
    setInput('');

    let convId = activeId;
    if (!convId) {
      const conv = await createConversation(question, scanContextId);
      skipLoad.current = conv.id; // its messages are already on screen
      convId = conv.id;
      setActiveId(conv.id);
    }
    const history = messages;
    const withQuestion = [...messages, userMessage(question)];
    setMessages(withQuestion);
    await saveMessages(convId, withQuestion); // keep the question even if the answer fails
    await ask(convId, question, history, withQuestion, scan);
  }

  async function regenerate() {
    if (!activeId || thinking) return;
    const lastUser = [...messages].reverse().find((m) => m.role === 'user');
    if (!lastUser) return;
    const idx = messages.findIndex((m) => m.id === lastUser.id);
    const history = messages.slice(0, idx);
    const withQuestion = messages.slice(0, idx + 1);
    setMessages(withQuestion);
    await ask(activeId, lastUser.text, history, withQuestion, scan);
  }

  async function setFeedback(m: ChatMessage, value: 'up' | 'down') {
    if (!activeId) return;
    const next = messages.map((x) => (x.id === m.id ? { ...x, feedback: x.feedback === value ? undefined : value } : x));
    setMessages(next);
    await saveMessages(activeId, next);
  }

  function chooseScan(id: string | null) {
    setPicker(false);
    if (activeId) void setConversationScan(activeId, id ?? undefined);
    else setDraftScan(id);
  }

  const empty = messages.length === 0 && !thinking;
  const prompts = suggestedPrompts(scan);
  const canSend = input.trim().length > 0 && !thinking;

  if (!user) return null;

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <View style={styles.header}>
        <Pressable onPress={() => setDrawer(true)} style={styles.headerBtn} accessibilityLabel="Chat history" hitSlop={6}>
          <Ionicons name="menu" size={24} color={colors.text} />
        </Pressable>
        <View style={styles.headerCenter}>
          <Text style={styles.headerTitle} numberOfLines={1}>
            {activeConv?.title ?? 'SkinClin AI'}
          </Text>
          <Text style={styles.headerSub} numberOfLines={1}>
            {assistantLive ? 'Powered by Gemini · cites medical sources' : 'Demo mode · example answers'}
          </Text>
        </View>
        <Pressable onPress={newChat} style={styles.headerBtn} accessibilityLabel="New chat" hitSlop={6}>
          <Ionicons name="create-outline" size={22} color={colors.text} />
        </Pressable>
      </View>

      <KeyboardAvoidingView style={{ flex: 1 }} behavior="padding">
        <ScrollView ref={scroll} style={{ flex: 1 }} contentContainerStyle={[styles.scroll, empty && styles.scrollEmpty]} showsVerticalScrollIndicator={false} keyboardShouldPersistTaps="handled" keyboardDismissMode="on-drag">
          {empty ? (
            <View style={styles.emptyWrap}>
              <View style={styles.bigAvatar}>
                <Avatar />
              </View>
              <Text style={styles.emptyTitle}>How can I help with your skin today?</Text>
              <Text style={styles.emptySub}>Ask about your scan, treatments, or skin care. Answers cite trusted medical sources.</Text>

              {!keyboard.visible && (
                <View style={styles.grid}>
                  {prompts.map((p, i) => (
                    <Pressable key={p} style={({ pressed }) => [styles.promptCard, pressed && { opacity: 0.7 }]} onPress={() => send(p)}>
                      <Ionicons name={PROMPT_ICONS[i % PROMPT_ICONS.length]} size={20} color={colors.primary} />
                      <Text style={styles.promptText}>{p}</Text>
                    </Pressable>
                  ))}
                </View>
              )}
            </View>
          ) : (
            <>
              {messages.map((m, i) =>
                m.role === 'user' ? (
                  <UserMessage key={m.id} m={m} />
                ) : (
                  <AssistantMessage key={m.id} m={m} animate={m.id === freshId} isLast={i === messages.length - 1 && !thinking} onFeedback={(v) => setFeedback(m, v)} onRegenerate={regenerate} />
                ),
              )}
              {thinking && <TypingIndicator label={assistantLive ? 'Searching medical sources…' : 'Thinking…'} />}
            </>
          )}
        </ScrollView>

        <View style={[styles.composerWrap, { paddingBottom: keyboard.visible ? 8 : insets.bottom + 8 }]}>
          {scan && (
            <View style={styles.ctxRow}>
              <Pressable style={styles.ctxChip} onPress={() => setPicker(true)}>
                <ScanImage uri={scan.imageUri} width={22} height={22} radius={6} />
                <Text style={styles.ctxText} numberOfLines={1}>
                  {hasSkinHealth(scan) ? `${scan.predictions[0].label.split(' / ')[0]} · ${Math.round(scan.predictions[0].confidence * 100)}%` : scanTitle(scan)}
                </Text>
                <Pressable onPress={() => chooseScan(null)} hitSlop={10} accessibilityLabel="Unlink scan">
                  <Ionicons name="close-circle" size={17} color={colors.textFaint} />
                </Pressable>
              </Pressable>
            </View>
          )}

          <View style={styles.composer}>
            <Pressable onPress={() => setPicker(true)} style={styles.plus} accessibilityLabel="Link a scan" hitSlop={6}>
              <Ionicons name="add" size={24} color={colors.text} />
            </Pressable>
            <TextInput
              style={styles.input}
              placeholder={scan ? 'Ask about your result…' : 'Ask anything about skin health…'}
              placeholderTextColor={colors.textFaint}
              value={input}
              onChangeText={setInput}
              multiline
              maxLength={600}
            />
            <Pressable onPress={() => send(input)} disabled={!canSend} accessibilityLabel="Send">
              {canSend ? (
                <LinearGradient colors={gradients.brand} style={styles.send}>
                  <Ionicons name="arrow-up" size={20} color="#fff" />
                </LinearGradient>
              ) : (
                <View style={[styles.send, { backgroundColor: '#E5E9F2' }]}>
                  <Ionicons name="arrow-up" size={20} color="#fff" />
                </View>
              )}
            </Pressable>
          </View>
          <Text style={styles.footnote}>Not medical advice.</Text>
        </View>
      </KeyboardAvoidingView>

      <ScanPicker visible={picker} scans={scans} selectedId={scanContextId} onClose={() => setPicker(false)} onPick={chooseScan} onNewScan={() => { setPicker(false); router.push('/scan'); }} />

      <ChatDrawer
        open={drawer}
        onClose={() => setDrawer(false)}
        conversations={conversations}
        activeId={activeId}
        scans={scans}
        user={user}
        onSelect={openConversation}
        onNew={newChat}
        onRename={renameConversation}
        onDelete={(id) => {
          void deleteConversation(id);
          if (id === activeId) newChat();
        }}
        onHome={() => {
          setDrawer(false);
          router.replace('/home');
        }}
        onProfile={() => {
          setDrawer(false);
          router.push('/profile');
        }}
      />
    </SafeAreaView>
  );
}

/** Bottom sheet to link a scan to the chat (Android alert dialogs only fit three buttons). */
function ScanPicker({ visible, scans, selectedId, onClose, onPick, onNewScan }: { visible: boolean; scans: Scan[]; selectedId?: string; onClose(): void; onPick(id: string | null): void; onNewScan(): void }) {
  const insets = useSafeAreaInsets();
  return (
    <Modal visible={visible} transparent animationType="slide" onRequestClose={onClose}>
      <Pressable style={styles.sheetScrim} onPress={onClose} />
      <View style={[styles.sheet, { paddingBottom: insets.bottom + 12 }]}>
        <View style={styles.sheetHandle} />
        <Text style={styles.sheetTitle}>Link a scan to this chat</Text>
        <ScrollView style={{ maxHeight: 360 }} showsVerticalScrollIndicator={false}>
          {scans.slice(0, 12).map((s) => (
            <Pressable key={s.id} style={({ pressed }) => [styles.sheetRow, pressed && { backgroundColor: '#F3F5F9' }]} onPress={() => onPick(s.id)}>
              <ScanImage uri={s.imageUri} width={44} height={44} radius={12} cam={s.cam} camSize={s.camSize} showHeatmap />
              <View style={{ flex: 1 }}>
                <Text style={styles.sheetRowTitle} numberOfLines={1}>
                  {scanTitle(s)}
                </Text>
                <Text style={styles.sheetRowSub}>
                  {scanCode(s.id)} · {s.bodyArea} · {formatDay(s.createdAt)}
                </Text>
              </View>
              {s.id === selectedId && <Ionicons name="checkmark-circle" size={22} color={colors.primary} />}
            </Pressable>
          ))}
          {scans.length === 0 && <Text style={styles.sheetEmpty}>You have no scans yet.</Text>}
        </ScrollView>
        <Pressable style={styles.sheetRow} onPress={() => onPick(null)}>
          <View style={styles.sheetIcon}>
            <Ionicons name="chatbubble-ellipses-outline" size={20} color={colors.textMuted} />
          </View>
          <Text style={[styles.sheetRowTitle, { flex: 1 }]}>General question (no scan)</Text>
          {!selectedId && <Ionicons name="checkmark-circle" size={22} color={colors.primary} />}
        </Pressable>
        <Pressable style={styles.sheetRow} onPress={onNewScan}>
          <View style={[styles.sheetIcon, { backgroundColor: colors.primarySoft }]}>
            <Ionicons name="scan-outline" size={20} color={colors.primary} />
          </View>
          <Text style={[styles.sheetRowTitle, { flex: 1, color: colors.primary }]}>Take a new scan</Text>
        </Pressable>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#fff' },
  header: { flexDirection: 'row', alignItems: 'center', paddingHorizontal: 10, paddingVertical: 6, borderBottomWidth: 1, borderBottomColor: '#F0F2F7' },
  headerBtn: { width: 44, height: 44, borderRadius: 22, alignItems: 'center', justifyContent: 'center' },
  headerCenter: { flex: 1, alignItems: 'center', paddingHorizontal: 4 },
  headerTitle: { fontSize: 16.5, fontWeight: '700', color: colors.text },
  headerSub: { fontSize: 11.5, color: colors.textMuted, marginTop: 1 },
  scroll: { paddingHorizontal: 18, paddingTop: 20, paddingBottom: 12 },
  scrollEmpty: { flexGrow: 1, justifyContent: 'center' },
  emptyWrap: { alignItems: 'center', paddingBottom: 12 },
  bigAvatar: { transform: [{ scale: 1.9 }], marginBottom: 22 },
  emptyTitle: { fontSize: 23, fontWeight: '800', color: colors.text, textAlign: 'center', letterSpacing: -0.4, lineHeight: 29 },
  emptySub: { fontSize: 14, color: colors.textMuted, textAlign: 'center', marginTop: 8, lineHeight: 20, paddingHorizontal: 12 },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10, marginTop: 28, width: '100%' },
  promptCard: { width: '48.5%', minHeight: 96, backgroundColor: '#fff', borderRadius: radius.lg, borderWidth: 1, borderColor: colors.border, padding: 14, justifyContent: 'space-between', ...shadow.card },
  promptText: { fontSize: 13.5, fontWeight: '600', color: colors.text, lineHeight: 18, marginTop: 10 },
  composerWrap: { paddingHorizontal: 12, paddingTop: 6, backgroundColor: '#fff' },
  ctxRow: { flexDirection: 'row', marginBottom: 8, marginLeft: 4 },
  ctxChip: { flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: '#F1F4F9', borderRadius: radius.pill, paddingLeft: 6, paddingRight: 10, paddingVertical: 5, maxWidth: '85%' },
  ctxText: { fontSize: 12.5, fontWeight: '600', color: colors.text, flexShrink: 1 },
  composer: { flexDirection: 'row', alignItems: 'flex-end', gap: 6, backgroundColor: '#fff', borderRadius: 28, borderWidth: 1, borderColor: '#DCE1EC', paddingHorizontal: 6, paddingVertical: 6, ...shadow.card },
  plus: { width: 40, height: 40, borderRadius: 20, alignItems: 'center', justifyContent: 'center', backgroundColor: '#F1F4F9' },
  input: { flex: 1, fontSize: 16, color: colors.text, maxHeight: 130, paddingTop: 9, paddingBottom: 9, paddingHorizontal: 6 },
  send: { width: 40, height: 40, borderRadius: 20, alignItems: 'center', justifyContent: 'center' },
  footnote: { fontSize: 11, color: colors.textFaint, textAlign: 'center', marginTop: 6 },
  sheetScrim: { flex: 1, backgroundColor: 'rgba(6,14,32,0.45)' },
  sheet: { backgroundColor: '#fff', borderTopLeftRadius: 24, borderTopRightRadius: 24, paddingHorizontal: 16, paddingTop: 10 },
  sheetHandle: { alignSelf: 'center', width: 40, height: 4, borderRadius: 2, backgroundColor: '#D8DDE8', marginBottom: 12 },
  sheetTitle: { fontSize: 17, fontWeight: '700', color: colors.text, marginBottom: 8 },
  sheetRow: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 10, paddingHorizontal: 6, borderRadius: 14 },
  sheetRowTitle: { fontSize: 15, fontWeight: '600', color: colors.text },
  sheetRowSub: { fontSize: 12, color: colors.textMuted, marginTop: 2 },
  sheetIcon: { width: 44, height: 44, borderRadius: 12, backgroundColor: '#F1F4F9', alignItems: 'center', justifyContent: 'center' },
  sheetEmpty: { fontSize: 14, color: colors.textMuted, paddingVertical: 16, textAlign: 'center' },
});
