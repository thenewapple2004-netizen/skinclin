import { Ionicons } from '@expo/vector-icons';
import { router } from 'expo-router';
import { Alert, FlatList, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { ScanImage } from '@/components/ScanImage';
import { PrimaryButton, RiskPill } from '@/components/ui';
import { useApp } from '@/store/AppStore';
import { colors, radius, shadow } from '@/theme';
import type { Scan } from '@/types';
import { formatDateTime } from '@/utils';
import { hasSkinHealth, scanTitle } from '@/services/hybrid/router';

export default function HistoryScreen() {
  const { scans, removeScan, refreshScans, syncStatus, cloud } = useApp();
  const insets = useSafeAreaInsets();

  const confirmDelete = (scan: Scan) =>
    Alert.alert('Delete scan?', (cloud ? 'The photo and its analysis will be removed from this device and your account.' : 'The photo and its analysis will be removed from this device.'), [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Delete', style: 'destructive', onPress: () => removeScan(scan.id) },
    ]);

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: colors.bg }} edges={['top']}>
      <View style={styles.nav}>
        <Pressable onPress={() => (router.canGoBack() ? router.back() : router.replace('/home'))} style={styles.navBtn}>
          <Ionicons name="chevron-back" size={22} color={colors.text} />
        </Pressable>
        <Text style={styles.navTitle}>Scan History</Text>
        <View style={{ width: 40 }} />
      </View>

      <FlatList
        data={scans}
        refreshing={cloud && syncStatus === 'syncing'}
        onRefresh={cloud ? refreshScans : undefined}
        keyExtractor={(s) => s.id}
        contentContainerStyle={[styles.list, { paddingBottom: 20 + insets.bottom }]}
        ListHeaderComponent={scans.length ? <Text style={styles.count}>{scans.length} {scans.length === 1 ? 'scan' : 'scans'} · {cloud ? 'synced to your account' : 'stored on this device'}</Text> : undefined}
        ListEmptyComponent={
          <View style={styles.empty}>
            <Ionicons name="time-outline" size={40} color={colors.textFaint} />
            <Text style={styles.emptyTitle}>No scans yet</Text>
            <Text style={styles.emptySub}>Your completed analyses will be listed here.</Text>
            <View style={{ alignSelf: 'stretch', marginTop: 12 }}>
              <PrimaryButton label="Start a scan" icon="camera-outline" onPress={() => router.push('/scan')} />
            </View>
          </View>
        }
        renderItem={({ item }) => (
          <Pressable style={styles.item} onPress={() => router.push(`/result/${item.id}`)} onLongPress={() => confirmDelete(item)}>
            <ScanImage uri={item.imageUri} width={64} height={64} radius={14} cam={item.cam} camSize={item.camSize} showHeatmap />
            <View style={{ flex: 1 }}>
              <Text style={styles.title} numberOfLines={1}>
                {scanTitle(item)}
              </Text>
              <Text style={styles.sub}>
                {item.bodyArea} · {formatDateTime(item.createdAt)}
              </Text>
              {hasSkinHealth(item) && (
                <View style={{ marginTop: 6 }}>
                  <RiskPill risk={item.risk} />
                </View>
              )}
            </View>
            <View style={{ alignItems: 'flex-end', gap: 10 }}>
              {hasSkinHealth(item) && <Text style={styles.pct}>{Math.round(item.predictions[0].confidence * 100)}%</Text>}
              <Pressable onPress={() => confirmDelete(item)} hitSlop={10}>
                <Ionicons name="trash-outline" size={18} color={colors.textFaint} />
              </Pressable>
            </View>
          </Pressable>
        )}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  nav: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 20, paddingVertical: 8 },
  navBtn: { width: 40, height: 40, borderRadius: 20, backgroundColor: colors.surface, borderWidth: 1, borderColor: colors.border, alignItems: 'center', justifyContent: 'center' },
  navTitle: { fontSize: 17, fontWeight: '700', color: colors.text },
  list: { padding: 20, paddingTop: 8, gap: 12, flexGrow: 1 },
  count: { fontSize: 13, color: colors.textMuted, marginBottom: 4 },
  item: { flexDirection: 'row', alignItems: 'center', gap: 12, backgroundColor: colors.surface, borderRadius: radius.lg, padding: 12, borderWidth: 1, borderColor: colors.border, ...shadow.card },
  title: { fontSize: 15, fontWeight: '700', color: colors.text },
  sub: { fontSize: 12, color: colors.textMuted, marginTop: 2 },
  pct: { fontSize: 16, fontWeight: '800', color: colors.text },
  empty: { flex: 1, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 20, gap: 6 },
  emptyTitle: { fontSize: 17, fontWeight: '700', color: colors.text, marginTop: 6 },
  emptySub: { fontSize: 14, color: colors.textMuted, textAlign: 'center' },
});
