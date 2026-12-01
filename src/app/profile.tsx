import { Ionicons } from '@expo/vector-icons';
import Constants from 'expo-constants';
import { LinearGradient } from 'expo-linear-gradient';
import { router } from 'expo-router';
import { useEffect, useState, useSyncExternalStore } from 'react';
import { Alert, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { CompanyBadge } from '@/components/CompanyBadge';
import { Card, Disclaimer, type IconName } from '@/components/ui';
import { assistantLive } from '@/services/assistant';
import { hasLlmConsent, setLlmConsent } from '@/services/consent';
import { getModel, getModelInfo, subscribeModelInfo, type ModelState } from '@/services/model/runtime';
import { getKbStatus, loadKb, subscribeKbStatus, type KbState } from '@/services/rag/store';
import { useApp, type SyncStatus } from '@/store/AppStore';
import { colors, gradients, radius } from '@/theme';
import { hasSkinHealth } from '@/services/hybrid/router';

const SYNC_LABEL: Record<SyncStatus, { icon: IconName; detail: string }> = {
  off: { icon: 'cloud-offline-outline', detail: 'Demo mode' },
  idle: { icon: 'cloud-done-outline', detail: 'Up to date' },
  syncing: { icon: 'sync-outline', detail: 'Syncing…' },
  error: { icon: 'cloud-offline-outline', detail: 'Offline' },
};

const KB_DETAIL: Record<KbState, string> = {
  'not-configured': 'Not set up',
  'not-downloaded': 'Not downloaded',
  downloading: 'Downloading…',
  ready: 'Installed',
  error: 'Problem',
};

const MODEL_LABEL: Record<ModelState, { icon: IconName; short: string }> = {
  loading: { icon: 'hardware-chip-outline', short: 'Loading…' },
  ready: { icon: 'hardware-chip-outline', short: 'On-device' },
  untrained: { icon: 'flask-outline', short: 'Not installed' },
  unavailable: { icon: 'flask-outline', short: 'Unavailable' },
  error: { icon: 'warning-outline', short: 'Error' },
};

export default function ProfileScreen() {
  const { user, scans, cloud, syncStatus, syncError, refreshScans, signOut, clearScans, deleteAccount } = useApp();
  const model = useSyncExternalStore(subscribeModelInfo, getModelInfo);
  const kb = useSyncExternalStore(subscribeKbStatus, getKbStatus);
  const [consent, setConsent] = useState(false);
  useEffect(() => void getModel(), []);
  useEffect(() => {
    if (user) hasLlmConsent(user.id).then(setConsent);
    void loadKb();
  }, [user]);

  const toggleConsent = () => {
    if (!user) return;
    if (consent) {
      Alert.alert('Stop sharing with Google Gemini?', 'The assistant will ask again before your next question.', [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Withdraw', style: 'destructive', onPress: () => setLlmConsent(user.id, false).then(() => setConsent(false)) },
      ]);
    } else {
      Alert.alert('AI data sharing', 'You will be asked for permission the next time you use the assistant.');
    }
  };
  const insets = useSafeAreaInsets();
  if (!user) return null;

  const initials = user.name
    .split(' ')
    .map((p) => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase();
  const since = new Date(user.createdAt).toLocaleDateString(undefined, { month: 'long', year: 'numeric' });

  const confirmClear = () =>
    Alert.alert('Delete all scans?', 'All photos, analyses and conversations on this device will be removed.', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete all', style: 'destructive', onPress: clearScans },
    ]);

  const confirmDeleteAccount = () =>
    Alert.alert(
      'Delete your account?',
      cloud
        ? 'Your account, synced results and all data on this device will be permanently deleted. This cannot be undone.'
        : 'Your account and all scans on this device will be permanently deleted. This cannot be undone.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete account',
          style: 'destructive',
          onPress: async () => {
            try {
              await deleteAccount();
              router.replace('/sign-in');
            } catch (e) {
              Alert.alert('Could not delete account', e instanceof Error ? e.message : 'Please check your connection and try again.');
            }
          },
        },
      ],
    );

  const sync = SYNC_LABEL[syncStatus];

  const confirmSignOut = () =>
    Alert.alert('Sign out?', 'Your scans stay saved on this device for when you sign back in.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Sign out',
        style: 'destructive',
        onPress: async () => {
          await signOut();
          router.replace('/sign-in');
        },
      },
    ]);

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }} edges={['top']}>
      <View style={styles.nav}>
        <Pressable onPress={() => (router.canGoBack() ? router.back() : router.replace('/home'))} style={styles.navBtn}>
          <Ionicons name="chevron-back" size={22} color={colors.text} />
        </Pressable>
        <Text style={styles.navTitle}>Profile</Text>
        <View style={{ width: 40 }} />
      </View>

      <ScrollView contentContainerStyle={[styles.scroll, { paddingBottom: 40 + insets.bottom }]}>
        <View style={styles.hero}>
          <LinearGradient colors={gradients.brand} style={styles.avatar}>
            <Text style={styles.avatarText}>{initials}</Text>
          </LinearGradient>
          <Text style={styles.name}>{user.name}</Text>
          <Text style={styles.email}>{user.email}</Text>
          <View style={styles.roleTag}>
            <Ionicons name={user.role === 'clinician' ? 'medkit' : 'person'} size={12} color={colors.primary} />
            <Text style={styles.roleText}>{user.role === 'clinician' ? `Clinician${user.licence ? ` · ${user.licence}` : ''}` : 'Patient'}</Text>
          </View>
        </View>

        <View style={styles.stats}>
          <Card style={styles.stat}>
            <Text style={styles.statValue}>{scans.length}</Text>
            <Text style={styles.statLabel}>Scans</Text>
          </Card>
          <Card style={styles.stat}>
            <Text style={styles.statValue}>{scans.filter((s) => hasSkinHealth(s) && s.risk !== 'low').length}</Text>
            <Text style={styles.statLabel}>Need attention</Text>
          </Card>
          <Card style={styles.stat}>
            <Text style={[styles.statValue, { fontSize: 15 }]}>{since}</Text>
            <Text style={styles.statLabel}>Member since</Text>
          </Card>
        </View>

        <Card style={{ padding: 4 }}>
          <Row icon="time-outline" label="Scan history" onPress={() => router.push('/history')} />
          <Row
            icon={sync.icon}
            label="Cloud sync"
            detail={syncStatus === 'error' && syncError ? 'Offline · tap to retry' : sync.detail}
            onPress={() => (cloud ? refreshScans() : Alert.alert('Cloud sync', 'This build runs in on-device demo mode. Connect a Supabase project to sync your results across devices.'))}
          />
          <Row
            icon={MODEL_LABEL[model.state].icon}
            label="AI model"
            detail={MODEL_LABEL[model.state].short}
            onPress={() => Alert.alert('AI model', model.detail)}
          />
          <Row icon="library-outline" label="Medical library" detail={KB_DETAIL[kb.state]} onPress={() => router.push('/knowledge')} />
          {assistantLive && <Row icon="hand-left-outline" label="AI data sharing" detail={consent ? 'Allowed' : 'Not allowed'} onPress={toggleConsent} />}
          <Row icon="shield-checkmark-outline" label="Privacy" detail="Photos stay on device" onPress={() => Alert.alert('Privacy', cloud ? 'Your photos and chats are stored only on this device. Only analysis results (conditions, confidence, heatmap data) sync to your account.' : 'Your photos and analyses are stored only on this device. Nothing is uploaded.')} />
          <Row icon="trash-outline" label="Delete all scans" danger onPress={confirmClear} />
          <Row icon="person-remove-outline" label="Delete account" danger onPress={confirmDeleteAccount} last />
        </Card>

        <Pressable onPress={confirmSignOut} style={styles.signOut}>
          <Ionicons name="log-out-outline" size={18} color={colors.danger} />
          <Text style={styles.signOutText}>Sign out</Text>
        </Pressable>

        <Disclaimer text="SkinClin AI provides AI-assisted screening for informational purposes only. It is not a medical diagnosis." />
        <View style={{ marginTop: 20, alignItems: 'center', gap: 6 }}>
          <CompanyBadge width={120} />
          <Text style={styles.version}>Version {Constants.expoConfig?.version ?? '1.0.0'}</Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

function Row({ icon, label, detail, onPress, danger, last }: { icon: IconName; label: string; detail?: string; onPress: () => void; danger?: boolean; last?: boolean }) {
  return (
    <Pressable onPress={onPress} style={[styles.row, !last && styles.rowBorder]}>
      <View style={[styles.rowIcon, danger && { backgroundColor: colors.dangerSoft }]}>
        <Ionicons name={icon} size={18} color={danger ? colors.danger : colors.primary} />
      </View>
      <Text style={[styles.rowLabel, danger && { color: colors.danger }]}>{label}</Text>
      {detail && <Text style={styles.rowDetail}>{detail}</Text>}
      <Ionicons name="chevron-forward" size={16} color={colors.textFaint} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  nav: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 20, paddingVertical: 8 },
  navBtn: { width: 40, height: 40, borderRadius: 20, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.border, alignItems: 'center', justifyContent: 'center' },
  navTitle: { fontSize: 17, fontWeight: '700', color: colors.text },
  scroll: { padding: 20, paddingBottom: 40 },
  hero: { alignItems: 'center', marginBottom: 20 },
  avatar: { width: 84, height: 84, borderRadius: 42, alignItems: 'center', justifyContent: 'center', marginBottom: 12 },
  avatarText: { color: '#fff', fontSize: 28, fontWeight: '800' },
  name: { fontSize: 22, fontWeight: '800', color: colors.text },
  email: { fontSize: 14, color: colors.textMuted, marginTop: 2 },
  roleTag: { flexDirection: 'row', alignItems: 'center', gap: 5, backgroundColor: colors.primarySoft, paddingHorizontal: 10, paddingVertical: 5, borderRadius: radius.pill, marginTop: 10 },
  roleText: { fontSize: 12, fontWeight: '600', color: colors.primary },
  stats: { flexDirection: 'row', gap: 10, marginBottom: 20 },
  stat: { flex: 1, alignItems: 'center', padding: 12 },
  statValue: { fontSize: 22, fontWeight: '800', color: colors.text, textAlign: 'center' },
  statLabel: { fontSize: 11.5, color: colors.textMuted, marginTop: 2, textAlign: 'center' },
  row: { flexDirection: 'row', alignItems: 'center', gap: 12, padding: 12 },
  rowBorder: { borderBottomWidth: 1, borderBottomColor: colors.border },
  rowIcon: { width: 34, height: 34, borderRadius: 10, backgroundColor: colors.primarySoft, alignItems: 'center', justifyContent: 'center' },
  rowLabel: { flex: 1, fontSize: 15, fontWeight: '600', color: colors.text },
  rowDetail: { fontSize: 12, color: colors.textFaint },
  signOut: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8, marginVertical: 20, paddingVertical: 14, borderRadius: radius.md, borderWidth: 1, borderColor: '#F5C2C2', backgroundColor: colors.surface },
  signOutText: { color: colors.danger, fontWeight: '700', fontSize: 15 },
  version: { fontSize: 12, color: colors.textFaint },
});
