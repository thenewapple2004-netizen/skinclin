// App state. Scans are local-first (AsyncStorage) so the app works offline.
// With Supabase configured, accounts live in Supabase Auth and scan RESULTS sync to the
// cloud; photos and chats stay on the device. Without it, the app runs in on-device demo mode.

import AsyncStorage from '@react-native-async-storage/async-storage';
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { cloudEnabled } from '@/lib/supabase';
import {
  cloudDeleteAccount,
  cloudDeleteScans,
  cloudFetchScans,
  cloudRestoreUser,
  cloudResetPassword,
  cloudSignIn,
  cloudSignOut,
  cloudSignUp,
  cloudUpsertScans,
  friendlyError,
  onCloudSignedOut,
} from '@/services/cloud';
import { deleteImage } from '@/services/images';
import type { ChatMessage, Conversation, Role, Scan, User } from '@/types';
import { chatTitle, newId } from '@/utils';

const KEY = {
  accounts: 'skinclin:accounts', // demo mode only
  session: 'skinclin:session', // demo mode only
  scans: (uid: string) => `skinclin:scans:${uid}`,
  pending: (uid: string) => `skinclin:pending-delete:${uid}`,
  chatPrefix: (uid: string) => `skinclin:chat:${uid}:`, // legacy: one chat per scan
  convs: (uid: string) => `skinclin:convs:${uid}`,
  conv: (uid: string, id: string) => `skinclin:conv:${uid}:${id}`,
  convPrefix: (uid: string) => `skinclin:conv:${uid}:`,
};

async function readJson<T>(key: string, fallback: T): Promise<T> {
  const raw = await AsyncStorage.getItem(key);
  return raw ? (JSON.parse(raw) as T) : fallback;
}
const writeJson = (key: string, value: unknown) => AsyncStorage.setItem(key, JSON.stringify(value));

export interface SignUpInput {
  name: string;
  email: string;
  password: string;
  role: Role;
  licence?: string;
}

export type SyncStatus = 'off' | 'idle' | 'syncing' | 'error';

interface AppState {
  ready: boolean;
  /** True when accounts and scan results are stored in Supabase. */
  cloud: boolean;
  user: User | null;
  scans: Scan[];
  syncStatus: SyncStatus;
  syncError: string | null;
  signIn(email: string, password: string): Promise<void>;
  /** Resolves `needsConfirmation: true` when the user must confirm their email before signing in. */
  signUp(input: SignUpInput): Promise<{ needsConfirmation: boolean }>;
  signOut(): Promise<void>;
  resetPassword(email: string): Promise<void>;
  deleteAccount(): Promise<void>;
  refreshScans(): Promise<void>;
  addScan(scan: Scan): Promise<void>;
  removeScan(id: string): Promise<void>;
  clearScans(): Promise<void>;
  getScan(id: string | undefined): Scan | undefined;
  conversations: Conversation[];
  createConversation(title: string, scanId?: string): Promise<Conversation>;
  loadMessages(id: string): Promise<ChatMessage[]>;
  saveMessages(id: string, messages: ChatMessage[]): Promise<void>;
  renameConversation(id: string, title: string): Promise<void>;
  setConversationScan(id: string, scanId?: string): Promise<void>;
  deleteConversation(id: string): Promise<void>;
}

const AppContext = createContext<AppState | null>(null);

const normalize = (email: string) => email.trim().toLowerCase();
const byNewest = (a: Scan, b: Scan) => b.createdAt - a.createdAt;

const byUpdated = (a: Conversation, b: Conversation) => b.updatedAt - a.updatedAt;

/** The conversation list; converts the old one-chat-per-scan storage the first time. */
async function loadConversations(uid: string): Promise<Conversation[]> {
  const stored = await AsyncStorage.getItem(KEY.convs(uid));
  if (stored) return (JSON.parse(stored) as Conversation[]).sort(byUpdated);

  const legacyKeys = (await AsyncStorage.getAllKeys()).filter((k) => k.startsWith(KEY.chatPrefix(uid)));
  const convs: Conversation[] = [];
  for (const key of legacyKeys) {
    const messages = await readJson<ChatMessage[]>(key, []);
    if (!messages.length) continue;
    const ctx = key.slice(KEY.chatPrefix(uid).length);
    const id = newId();
    const firstUser = messages.find((m) => m.role === 'user');
    convs.push({
      id,
      title: chatTitle(firstUser?.text ?? 'Earlier chat'),
      scanId: ctx === 'general' ? undefined : ctx,
      createdAt: messages[0].createdAt,
      updatedAt: messages[messages.length - 1].createdAt,
    });
    await writeJson(KEY.conv(uid, id), messages);
  }
  if (legacyKeys.length) await AsyncStorage.multiRemove(legacyKeys);
  await writeJson(KEY.convs(uid), convs);
  return convs.sort(byUpdated);
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [scans, setScans] = useState<Scan[]>([]);
  const [syncStatus, setSyncStatus] = useState<SyncStatus>(cloudEnabled ? 'idle' : 'off');
  const [syncError, setSyncError] = useState<string | null>(null);

  // Always-current copies for async callbacks (avoids stale closures during sync).
  const scansRef = useRef<Scan[]>([]);
  const convsRef = useRef<Conversation[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const userRef = useRef<User | null>(null);

  const commitScans = useCallback(async (next: Scan[], uid: string) => {
    scansRef.current = next;
    setScans(next);
    await writeJson(KEY.scans(uid), next);
  }, []);

  /** Push pending deletes + local-only scans, then pull the cloud list and merge. */
  const sync = useCallback(
    async (uid: string) => {
      if (!cloudEnabled) return;
      setSyncStatus('syncing');
      try {
        const pending = await readJson<string[] | 'all'>(KEY.pending(uid), []);
        if (pending === 'all') await cloudDeleteScans(uid);
        else await cloudDeleteScans(uid, pending);
        await AsyncStorage.removeItem(KEY.pending(uid));

        const local = scansRef.current;
        const remote = await cloudFetchScans(uid);
        const remoteIds = new Set(remote.map((r) => r.id));
        const localOnly = local.filter((s) => !remoteIds.has(s.id));
        await cloudUpsertScans(uid, localOnly);

        // Cloud rows have no photo; keep the local photo path when this device has it.
        const localById = new Map(local.map((s) => [s.id, s]));
        // `analysis` (routing decision, cosmetic metrics) is device-local too: keep it.
        const merged = [...remote.map((r) => ({ ...r, imageUri: localById.get(r.id)?.imageUri ?? '', analysis: localById.get(r.id)?.analysis })), ...localOnly].sort(byNewest);
        if (userRef.current?.id === uid) await commitScans(merged, uid);
        setSyncError(null);
        setSyncStatus('idle');
      } catch (e) {
        setSyncError(friendlyError(e));
        setSyncStatus('error');
      }
    },
    [commitScans],
  );

  const openUser = useCallback(
    async (u: User) => {
      const cached = await readJson<Scan[]>(KEY.scans(u.id), []);
      const convs = await loadConversations(u.id);
      scansRef.current = cached;
      convsRef.current = convs;
      userRef.current = u;
      setScans(cached);
      setConversations(convs);
      setUser(u);
      if (cloudEnabled) void sync(u.id);
    },
    [sync],
  );

  const closeUser = useCallback(() => {
    scansRef.current = [];
    convsRef.current = [];
    userRef.current = null;
    setUser(null);
    setScans([]);
    setConversations([]);
    setSyncError(null);
    setSyncStatus(cloudEnabled ? 'idle' : 'off');
  }, []);

  // Restore the previous session on launch.
  useEffect(() => {
    (async () => {
      try {
        if (cloudEnabled) {
          const restored = await cloudRestoreUser();
          if (restored) await openUser(restored);
        } else {
          const email = await AsyncStorage.getItem(KEY.session);
          const accounts = await readJson<Record<string, User>>(KEY.accounts, {});
          const account = email ? accounts[email] : undefined;
          if (account) await openUser({ ...account, id: account.id ?? account.email });
        }
      } finally {
        setReady(true);
      }
    })();
  }, [openUser]);

  // The server can end a session (revoked or expired); drop back to the sign-in screen.
  useEffect(() => (cloudEnabled ? onCloudSignedOut(closeUser) : undefined), [closeUser]);

  // ───────────────────────────── auth ─────────────────────────────

  const signIn = useCallback(
    async (email: string, password: string) => {
      if (cloudEnabled) {
        await openUser(await cloudSignIn(email, password));
        return;
      }
      const accounts = await readJson<Record<string, User>>(KEY.accounts, {});
      const account = accounts[normalize(email)];
      if (!account) throw new Error('No account found for this email. Create an account first.');
      await AsyncStorage.setItem(KEY.session, account.email);
      await openUser({ ...account, id: account.id ?? account.email });
    },
    [openUser],
  );

  const signUp = useCallback(
    async ({ password, ...input }: SignUpInput) => {
      if (cloudEnabled) {
        const created = await cloudSignUp({ ...input, password });
        if (!created) return { needsConfirmation: true };
        await openUser(created);
        return { needsConfirmation: false };
      }
      const email = normalize(input.email);
      const accounts = await readJson<Record<string, User>>(KEY.accounts, {});
      if (accounts[email]) throw new Error('An account with this email already exists. Sign in instead.');
      const account: User = { ...input, id: email, name: input.name.trim(), email, createdAt: Date.now() };
      await writeJson(KEY.accounts, { ...accounts, [email]: account });
      await AsyncStorage.setItem(KEY.session, email);
      await openUser(account);
      return { needsConfirmation: false };
    },
    [openUser],
  );

  const signOut = useCallback(async () => {
    if (cloudEnabled) await cloudSignOut().catch(() => undefined);
    await AsyncStorage.removeItem(KEY.session);
    closeUser();
  }, [closeUser]);

  const resetPassword = useCallback(async (email: string) => {
    if (!cloudEnabled) throw new Error('Password reset needs cloud accounts. This build is in on-device demo mode.');
    await cloudResetPassword(email);
  }, []);

  const wipeLocal = useCallback(async (uid: string) => {
    scansRef.current.forEach((s) => deleteImage(s.imageUri));
    const keys = await AsyncStorage.getAllKeys();
    await AsyncStorage.multiRemove(keys.filter((k) => k.startsWith(KEY.chatPrefix(uid)) || k.startsWith(KEY.convPrefix(uid))));
    await AsyncStorage.multiRemove([KEY.scans(uid), KEY.pending(uid), KEY.convs(uid)]);
  }, []);

  const deleteAccount = useCallback(async () => {
    const u = userRef.current;
    if (!u) return;
    if (cloudEnabled) {
      await cloudDeleteAccount();
    } else {
      const accounts = await readJson<Record<string, User>>(KEY.accounts, {});
      delete accounts[u.email];
      await writeJson(KEY.accounts, accounts);
    }
    await wipeLocal(u.id);
    await AsyncStorage.removeItem(KEY.session);
    closeUser();
  }, [wipeLocal, closeUser]);

  // ───────────────────────────── scans ─────────────────────────────

  const refreshScans = useCallback(async () => {
    if (userRef.current) await sync(userRef.current.id);
  }, [sync]);

  const addScan = useCallback(
    async (scan: Scan) => {
      const u = userRef.current;
      if (!u) return;
      await commitScans([scan, ...scansRef.current], u.id);
      if (cloudEnabled) {
        // Offline is fine: it stays local-only and the next sync pushes it.
        cloudUpsertScans(u.id, [scan]).catch((e) => {
          setSyncError(friendlyError(e));
          setSyncStatus('error');
        });
      }
    },
    [commitScans],
  );

  const queueCloudDelete = useCallback(async (uid: string, ids: string[] | 'all') => {
    try {
      await (ids === 'all' ? cloudDeleteScans(uid) : cloudDeleteScans(uid, ids));
    } catch {
      const pending = await readJson<string[] | 'all'>(KEY.pending(uid), []);
      const next = ids === 'all' || pending === 'all' ? 'all' : [...new Set([...pending, ...ids])];
      await writeJson(KEY.pending(uid), next);
      setSyncStatus('error');
      setSyncError('Offline: deletions will sync when you reconnect.');
    }
  }, []);

  const removeScan = useCallback(
    async (id: string) => {
      const u = userRef.current;
      if (!u) return;
      const scan = scansRef.current.find((s) => s.id === id);
      if (scan) deleteImage(scan.imageUri);
      await commitScans(scansRef.current.filter((s) => s.id !== id), u.id);
      if (cloudEnabled) await queueCloudDelete(u.id, [id]);
    },
    [commitScans, queueCloudDelete],
  );

  const clearScans = useCallback(async () => {
    const u = userRef.current;
    if (!u) return;
    scansRef.current.forEach((s) => deleteImage(s.imageUri));
    const keys = await AsyncStorage.getAllKeys();
    await AsyncStorage.multiRemove(keys.filter((k) => k.startsWith(KEY.chatPrefix(u.id)) || k.startsWith(KEY.convPrefix(u.id))));
    convsRef.current = [];
    setConversations([]);
    await writeJson(KEY.convs(u.id), []);
    await commitScans([], u.id);
    if (cloudEnabled) await queueCloudDelete(u.id, 'all');
  }, [commitScans, queueCloudDelete]);

  const getScan = useCallback((id: string | undefined) => scans.find((s) => s.id === id), [scans]);

  // ───────────────────────────── conversations ─────────────────────────────
  // Chats stay on the device in every mode.

  const commitConvs = useCallback(async (next: Conversation[], uid: string) => {
    const sorted = [...next].sort(byUpdated);
    convsRef.current = sorted;
    setConversations(sorted);
    await writeJson(KEY.convs(uid), sorted);
  }, []);

  const createConversation = useCallback(
    async (title: string, scanId?: string) => {
      const u = userRef.current;
      if (!u) throw new Error('Not signed in');
      const now = Date.now();
      const conv: Conversation = { id: newId(), title: chatTitle(title), scanId, createdAt: now, updatedAt: now };
      await commitConvs([conv, ...convsRef.current], u.id);
      return conv;
    },
    [commitConvs],
  );

  const loadMessages = useCallback(async (id: string) => {
    const u = userRef.current;
    return u ? readJson<ChatMessage[]>(KEY.conv(u.id, id), []) : [];
  }, []);

  const saveMessages = useCallback(
    async (id: string, messages: ChatMessage[]) => {
      const u = userRef.current;
      if (!u) return;
      await writeJson(KEY.conv(u.id, id), messages);
      const last = messages[messages.length - 1];
      await commitConvs(convsRef.current.map((c) => (c.id === id ? { ...c, updatedAt: last?.createdAt ?? Date.now() } : c)), u.id);
    },
    [commitConvs],
  );

  const renameConversation = useCallback(
    async (id: string, title: string) => {
      const u = userRef.current;
      if (u) await commitConvs(convsRef.current.map((c) => (c.id === id ? { ...c, title: chatTitle(title) } : c)), u.id);
    },
    [commitConvs],
  );

  const setConversationScan = useCallback(
    async (id: string, scanId?: string) => {
      const u = userRef.current;
      if (u) await commitConvs(convsRef.current.map((c) => (c.id === id ? { ...c, scanId } : c)), u.id);
    },
    [commitConvs],
  );

  const deleteConversation = useCallback(
    async (id: string) => {
      const u = userRef.current;
      if (!u) return;
      await AsyncStorage.removeItem(KEY.conv(u.id, id));
      await commitConvs(convsRef.current.filter((c) => c.id !== id), u.id);
    },
    [commitConvs],
  );

  const value = useMemo<AppState>(
    () => ({
      ready,
      cloud: cloudEnabled,
      user,
      scans,
      syncStatus,
      syncError,
      signIn,
      signUp,
      signOut,
      resetPassword,
      deleteAccount,
      refreshScans,
      addScan,
      removeScan,
      clearScans,
      getScan,
      conversations,
      createConversation,
      loadMessages,
      saveMessages,
      renameConversation,
      setConversationScan,
      deleteConversation,
    }),
    [ready, user, scans, syncStatus, syncError, signIn, signUp, signOut, resetPassword, deleteAccount, refreshScans, addScan, removeScan, clearScans, getScan, conversations, createConversation, loadMessages, saveMessages, renameConversation, setConversationScan, deleteConversation],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
