import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import { router } from 'expo-router';
import { Alert, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { ScanImage } from '@/components/ScanImage';
import { Card, RiskPill, SectionTitle, type IconName } from '@/components/ui';
import { useApp } from '@/store/AppStore';
import { colors, gradients, radius, shadow } from '@/theme';
import type { Scan } from '@/types';
import { formatDay, greeting } from '@/utils';
import { hasSkinHealth, scanTitle } from '@/services/hybrid/router';

const actionStyle = {
  capture: { icon: 'camera-outline' as IconName, color: colors.primary, bg: colors.primarySoft },
  analysis: { icon: 'analytics-outline' as IconName, color: colors.teal, bg: colors.tealSoft },
  heatmap: { icon: 'flame-outline' as IconName, color: colors.warning, bg: colors.warningSoft },
  ask: { icon: 'chatbubbles-outline' as IconName, color: colors.violet, bg: colors.violetSoft },
};

const RISK_PENALTY = { low: 8, moderate: 25, high: 45 };

/** 0–100 indicator from the last five scans' risk levels. Not a clinical score. */
function skinScore(scans: Scan[]) {
  const recent = scans.filter(hasSkinHealth).slice(0, 5);
  if (!recent.length) return null;
  return Math.round(100 - recent.reduce((s, x) => s + RISK_PENALTY[x.risk], 0) / recent.length);
}

export default function HomeScreen() {
  const { user, scans } = useApp();
  const insets = useSafeAreaInsets();
  const score = skinScore(scans);
  const attention = scans.filter((s) => hasSkinHealth(s) && s.risk !== 'low').length;

  const openLatestHeatmap = () => {
    if (!scans.length) {
      Alert.alert('No scans yet', 'Take your first scan to see the AI heatmap.', [
        { text: 'Not now', style: 'cancel' },
        { text: 'Start a scan', onPress: () => router.push('/scan') },
      ]);
      return;
    }
    router.push(`/result/${scans[0].id}`);
  };
  const actions = [
    { key: 'capture', label: 'Capture', hint: 'New scan', style: actionStyle.capture, onPress: () => router.push('/scan') },
    { key: 'analysis', label: 'AI Analysis', hint: 'Your results', style: actionStyle.analysis, onPress: () => router.push('/history') },
    { key: 'heatmap', label: 'Heatmap', hint: 'Latest scan', style: actionStyle.heatmap, onPress: openLatestHeatmap },
    { key: 'ask', label: 'Ask AI', hint: 'Assistant', style: actionStyle.ask, onPress: () => router.push('/assistant') },
  ];
  const initials = (user?.name ?? '?')
    .split(' ')
    .map((p) => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase();

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }} edges={['top']}>
      <ScrollView contentContainerStyle={[styles.scroll, { paddingBottom: 32 + insets.bottom }]} showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={styles.greet}>{greeting()}</Text>
            <Text style={styles.name} numberOfLines={1}>
              {user?.name.split(' ')[0]} 👋
            </Text>
          </View>
          <View style={styles.headerRight}>
            <Pressable style={styles.iconBtn} onPress={() => router.push('/history')}>
              <Ionicons name="time-outline" size={20} color={colors.text} />
            </Pressable>
            <Pressable onPress={() => router.push('/profile')}>
              <LinearGradient colors={gradients.brand} style={styles.avatar}>
                <Text style={styles.avatarText}>{initials}</Text>
              </LinearGradient>
            </Pressable>
          </View>
        </View>

        <Pressable onPress={() => router.push('/scan')} style={[shadow.lifted, { borderRadius: radius.xl }]}>
          <LinearGradient colors={gradients.hero} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={styles.hero}>
            <View style={styles.heroRing} />
            <View style={{ flex: 1 }}>
              <View style={styles.heroTag}>
                <Ionicons name="sparkles" size={12} color="#5EEAD4" />
                <Text style={styles.heroTagText}>AI-powered screening</Text>
              </View>
              <Text style={styles.heroTitle}>Start a new{'\n'}skin scan</Text>
              <Text style={styles.heroSub}>Results with visual explanation in seconds</Text>
              <View style={styles.heroBtn}>
                <Ionicons name="camera" size={16} color={colors.navy} />
                <Text style={styles.heroBtnText}>Scan now</Text>
              </View>
            </View>
            <View style={styles.heroIcon}>
              <Ionicons name="scan-outline" size={64} color="rgba(255,255,255,0.9)" />
            </View>
          </LinearGradient>
        </Pressable>

        <View style={styles.actions}>
          {actions.map((a) => (
            <Pressable key={a.key} onPress={a.onPress} style={({ pressed }) => [styles.action, pressed && { opacity: 0.7, transform: [{ scale: 0.97 }] }]} accessibilityRole="button" accessibilityLabel={a.label}>
              <View style={[styles.actionIcon, { backgroundColor: a.style.bg }]}>
                <Ionicons name={a.style.icon} size={24} color={a.style.color} />
              </View>
              <Text style={styles.actionLabel} numberOfLines={1}>
                {a.label}
              </Text>
              <Text style={styles.actionHint} numberOfLines={1}>
                {a.hint}
              </Text>
            </Pressable>
          ))}
        </View>

        <View style={styles.statsRow}>
          <Card style={styles.stat}>
            <Text style={styles.statLabel}>Skin health score</Text>
            <View style={{ flexDirection: 'row', alignItems: 'baseline', gap: 6 }}>
              <Text style={styles.statValue}>{score ?? '—'}</Text>
              <Text style={styles.statUnit}>/100</Text>
            </View>
            <View style={styles.trend}>
              <Ionicons name="pulse-outline" size={13} color={colors.textMuted} />
              <Text style={[styles.trendText, { color: colors.textMuted }]}>{score === null ? 'No scans yet' : 'Last 5 scans'}</Text>
            </View>
          </Card>
          <Card style={styles.stat}>
            <Text style={styles.statLabel}>Scans completed</Text>
            <View style={{ flexDirection: 'row', alignItems: 'baseline', gap: 6 }}>
              <Text style={styles.statValue}>{scans.length}</Text>
              <Text style={styles.statUnit}>total</Text>
            </View>
            <View style={styles.trend}>
              <Ionicons name={attention ? 'alert-circle-outline' : 'checkmark-circle-outline'} size={13} color={attention ? colors.warning : colors.success} />
              <Text style={[styles.trendText, { color: attention ? colors.warning : colors.success }]}>
                {attention ? `${attention} need attention` : 'All clear'}
              </Text>
            </View>
          </Card>
        </View>

        <Pressable onPress={() => router.push('/history')}>
          <SectionTitle title="Recent analyses" action={scans.length ? 'View all' : undefined} />
        </Pressable>
        {scans.length === 0 ? (
          <Card style={styles.empty}>
            <View style={styles.emptyIcon}>
              <Ionicons name="images-outline" size={26} color={colors.primary} />
            </View>
            <Text style={styles.emptyTitle}>No scans yet</Text>
            <Text style={styles.emptySub}>Your analyses will appear here. Start your first scan to see AI insights and heatmaps.</Text>
          </Card>
        ) : (
          <Card style={{ padding: 6 }}>
            {scans.slice(0, 3).map((s, i) => (
              <Pressable key={s.id} onPress={() => router.push(`/result/${s.id}`)} style={[styles.row, i > 0 && styles.rowBorder]}>
                <ScanImage uri={s.imageUri} width={52} height={52} radius={14} />
                <View style={{ flex: 1 }}>
                  <Text style={styles.rowTitle} numberOfLines={1}>
                    {scanTitle(s)}
                  </Text>
                  <Text style={styles.rowSub}>
                    {s.bodyArea} · {formatDay(s.createdAt)}
                  </Text>
                  {hasSkinHealth(s) && (
                    <View style={{ marginTop: 6 }}>
                      <RiskPill risk={s.risk} />
                    </View>
                  )}
                </View>
                {hasSkinHealth(s) && (
                  <View style={{ alignItems: 'flex-end' }}>
                    <Text style={styles.score}>{Math.round(s.predictions[0].confidence * 100)}%</Text>
                    <Text style={styles.scoreLabel}>match</Text>
                  </View>
                )}
              </Pressable>
            ))}
          </Card>
        )}

        <Pressable onPress={() => router.push('/assistant')} style={{ marginTop: 18 }}>
          <LinearGradient colors={gradients.ai} start={{ x: 0, y: 0 }} end={{ x: 1, y: 0 }} style={styles.aiCard}>
            <View style={styles.aiIcon}>
              <Ionicons name="sparkles" size={20} color="#fff" />
            </View>
            <View style={{ flex: 1 }}>
              <Text style={styles.aiTitle}>Ask SkinClin Assistant</Text>
              <Text style={styles.aiSub}>Evidence-based answers with medical references</Text>
            </View>
            <Ionicons name="arrow-forward" size={20} color="#fff" />
          </LinearGradient>
        </Pressable>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  scroll: { padding: 20, paddingBottom: 40 },
  header: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 },
  greet: { fontSize: 14, color: colors.textMuted },
  name: { fontSize: 24, fontWeight: '800', color: colors.text, letterSpacing: -0.4 },
  headerRight: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  iconBtn: { width: 42, height: 42, borderRadius: 21, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.border, alignItems: 'center', justifyContent: 'center' },
  avatar: { width: 42, height: 42, borderRadius: 21, alignItems: 'center', justifyContent: 'center' },
  avatarText: { color: '#fff', fontWeight: '700' },
  hero: { borderRadius: radius.xl, padding: 20, flexDirection: 'row', overflow: 'hidden' },
  heroRing: { position: 'absolute', right: -40, top: -40, width: 200, height: 200, borderRadius: 100, borderWidth: 30, borderColor: 'rgba(94,234,212,0.12)' },
  heroTag: { flexDirection: 'row', alignItems: 'center', gap: 6, alignSelf: 'flex-start', backgroundColor: 'rgba(255,255,255,0.1)', paddingHorizontal: 10, paddingVertical: 5, borderRadius: radius.pill },
  heroTagText: { color: '#CFE0FF', fontSize: 11, fontWeight: '600' },
  heroTitle: { color: '#fff', fontSize: 24, fontWeight: '800', marginTop: 12, lineHeight: 29 },
  heroSub: { color: '#B6C6E6', fontSize: 13, marginTop: 6 },
  heroBtn: { flexDirection: 'row', alignItems: 'center', gap: 6, alignSelf: 'flex-start', backgroundColor: '#fff', paddingHorizontal: 14, paddingVertical: 9, borderRadius: radius.pill, marginTop: 16 },
  heroBtnText: { color: colors.navy, fontWeight: '700', fontSize: 13 },
  heroIcon: { justifyContent: 'center', paddingLeft: 8 },
  actions: { flexDirection: 'row', gap: 10, marginTop: 20, marginBottom: 20 },
  action: { flex: 1, alignItems: 'center', backgroundColor: colors.surface, borderRadius: radius.lg, paddingVertical: 14, paddingHorizontal: 4, borderWidth: 1, borderColor: colors.border, ...shadow.card },
  actionIcon: { width: 48, height: 48, borderRadius: 16, alignItems: 'center', justifyContent: 'center' },
  actionLabel: { fontSize: 12.5, fontWeight: '700', color: colors.text, marginTop: 8 },
  actionHint: { fontSize: 10.5, color: colors.textFaint, marginTop: 1 },
  statsRow: { flexDirection: 'row', gap: 12, marginBottom: 24 },
  stat: { flex: 1, padding: 14 },
  statLabel: { fontSize: 12, color: colors.textMuted, fontWeight: '600' },
  statValue: { fontSize: 28, fontWeight: '800', color: colors.text, marginTop: 4 },
  statUnit: { fontSize: 13, color: colors.textFaint, fontWeight: '600' },
  trend: { flexDirection: 'row', alignItems: 'center', gap: 4, marginTop: 4 },
  trendText: { fontSize: 12, color: colors.success, fontWeight: '600' },
  empty: { alignItems: 'center', paddingVertical: 24 },
  emptyIcon: { width: 56, height: 56, borderRadius: 18, backgroundColor: colors.primarySoft, alignItems: 'center', justifyContent: 'center', marginBottom: 10 },
  emptyTitle: { fontSize: 16, fontWeight: '700', color: colors.text },
  emptySub: { fontSize: 13, color: colors.textMuted, textAlign: 'center', marginTop: 4, lineHeight: 19, paddingHorizontal: 12 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 12, padding: 10 },
  rowBorder: { borderTopWidth: 1, borderTopColor: colors.border },
  rowTitle: { fontSize: 15, fontWeight: '700', color: colors.text },
  rowSub: { fontSize: 12, color: colors.textMuted, marginTop: 2 },
  score: { fontSize: 17, fontWeight: '800', color: colors.text },
  scoreLabel: { fontSize: 11, color: colors.textFaint },
  aiCard: { borderRadius: radius.lg, padding: 16, flexDirection: 'row', alignItems: 'center', gap: 12 },
  aiIcon: { width: 42, height: 42, borderRadius: 12, backgroundColor: 'rgba(255,255,255,0.18)', alignItems: 'center', justifyContent: 'center' },
  aiTitle: { color: '#fff', fontSize: 15, fontWeight: '700' },
  aiSub: { color: '#E4DBFF', fontSize: 12, marginTop: 2 },
});
