import { Ionicons } from '@expo/vector-icons';
import { useEffect, useMemo, useState } from 'react';
import { Alert, Animated, Easing, Keyboard, Modal, Pressable, ScrollView, StyleSheet, Text, TextInput, View, useWindowDimensions } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { CompanyMark } from '@/components/CompanyBadge';
import { colors, radius } from '@/theme';
import type { Conversation, Scan, User } from '@/types';
import { groupByRecency } from '@/utils';
import { scanTitle } from '@/services/hybrid/router';

interface Props {
  open: boolean;
  onClose(): void;
  conversations: Conversation[];
  activeId: string | null;
  scans: Scan[];
  user: User;
  onSelect(id: string): void;
  onNew(): void;
  onRename(id: string, title: string): void;
  onDelete(id: string): void;
  onHome(): void;
  onProfile(): void;
}

/** ChatGPT-style slide-out chat history. */
export function ChatDrawer(props: Props) {
  const { open, onClose, conversations, activeId, scans, user, onSelect, onNew, onRename, onDelete, onHome, onProfile } = props;
  const { width } = useWindowDimensions();
  const insets = useSafeAreaInsets();
  const drawerWidth = Math.min(340, width * 0.84);
  const [progress] = useState(() => new Animated.Value(0));
  const [mounted, setMounted] = useState(open);
  if (open && !mounted) setMounted(true); // mount before animating in
  const [query, setQuery] = useState('');
  const [renaming, setRenaming] = useState<Conversation | null>(null);
  const [draftTitle, setDraftTitle] = useState('');

  useEffect(() => {
    Animated.timing(progress, { toValue: open ? 1 : 0, duration: 240, easing: Easing.out(Easing.cubic), useNativeDriver: true }).start(({ finished }) => {
      if (finished && !open) setMounted(false);
    });
    if (open) Keyboard.dismiss();
  }, [open, progress]);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    return groupByRecency(q ? conversations.filter((c) => c.title.toLowerCase().includes(q)) : conversations);
  }, [conversations, query]);

  if (!mounted) return null;

  const scanLabel = (c: Conversation) => {
    const s = scans.find((x) => x.id === c.scanId);
    return s ? scanTitle(s).split(' / ')[0] : null;
  };

  const rowMenu = (c: Conversation) =>
    Alert.alert(c.title, undefined, [
      {
        text: 'Rename',
        onPress: () => {
          setDraftTitle(c.title);
          setRenaming(c);
        },
      },
      {
        text: 'Delete',
        style: 'destructive',
        onPress: () => Alert.alert('Delete this chat?', 'This conversation will be removed from this device.', [{ text: 'Cancel', style: 'cancel' }, { text: 'Delete', style: 'destructive', onPress: () => onDelete(c.id) }]),
      },
      { text: 'Cancel', style: 'cancel' },
    ]);

  const initials = user.name
    .split(' ')
    .map((p) => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase();

  return (
    <View style={StyleSheet.absoluteFill} pointerEvents={open ? 'auto' : 'none'}>
      <Animated.View style={[styles.scrim, { opacity: progress }]}>
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} accessibilityLabel="Close chat history" />
      </Animated.View>

      <Animated.View
        style={[styles.drawer, { width: drawerWidth, paddingTop: insets.top + 10, paddingBottom: insets.bottom + 10, transform: [{ translateX: progress.interpolate({ inputRange: [0, 1], outputRange: [-drawerWidth, 0] }) }] }]}
      >
        <View style={styles.top}>
          <View style={styles.brand}>
            <View style={styles.logo}>
              <CompanyMark size={26} />
            </View>
            <Text style={styles.brandText}>Chats</Text>
          </View>
          <Pressable onPress={onClose} hitSlop={10} style={styles.iconBtn}>
            <Ionicons name="close" size={22} color={colors.text} />
          </Pressable>
        </View>

        <Pressable onPress={onNew} style={({ pressed }) => [styles.newChat, pressed && { opacity: 0.7 }]}>
          <Ionicons name="create-outline" size={20} color={colors.text} />
          <Text style={styles.newChatText}>New chat</Text>
        </Pressable>

        <View style={styles.search}>
          <Ionicons name="search" size={16} color={colors.textFaint} />
          <TextInput style={styles.searchInput} placeholder="Search chats" placeholderTextColor={colors.textFaint} value={query} onChangeText={setQuery} returnKeyType="search" />
          {!!query && (
            <Pressable onPress={() => setQuery('')} hitSlop={8}>
              <Ionicons name="close-circle" size={16} color={colors.textFaint} />
            </Pressable>
          )}
        </View>

        <ScrollView style={{ flex: 1 }} contentContainerStyle={{ paddingBottom: 12 }} showsVerticalScrollIndicator={false} keyboardShouldPersistTaps="handled">
          {groups.length === 0 ? (
            <View style={styles.empty}>
              <Ionicons name="chatbubbles-outline" size={28} color={colors.textFaint} />
              <Text style={styles.emptyText}>{query ? 'No chats match your search.' : 'Your conversations will appear here.'}</Text>
            </View>
          ) : (
            groups.map((g) => (
              <View key={g.title}>
                <Text style={styles.groupTitle}>{g.title}</Text>
                {g.items.map((c) => {
                  const active = c.id === activeId;
                  const scan = scanLabel(c);
                  return (
                    <Pressable
                      key={c.id}
                      onPress={() => onSelect(c.id)}
                      onLongPress={() => rowMenu(c)}
                      style={({ pressed }) => [styles.row, active && styles.rowActive, pressed && !active && { backgroundColor: '#F3F5F9' }]}
                    >
                      <View style={{ flex: 1 }}>
                        <Text style={[styles.rowTitle, active && { fontWeight: '700' }]} numberOfLines={1}>
                          {c.title}
                        </Text>
                        {scan && (
                          <View style={styles.scanTag}>
                            <Ionicons name="scan-outline" size={11} color={colors.primary} />
                            <Text style={styles.scanTagText} numberOfLines={1}>
                              {scan}
                            </Text>
                          </View>
                        )}
                      </View>
                      <Pressable onPress={() => rowMenu(c)} hitSlop={10}>
                        <Ionicons name="ellipsis-horizontal" size={18} color={colors.textFaint} />
                      </Pressable>
                    </Pressable>
                  );
                })}
              </View>
            ))
          )}
        </ScrollView>

        <View style={styles.footer}>
          <Pressable onPress={onHome} style={styles.footerBtn}>
            <Ionicons name="home-outline" size={19} color={colors.text} />
            <Text style={styles.footerText}>Home</Text>
          </Pressable>
          <Pressable onPress={onProfile} style={[styles.footerBtn, { flex: 1.4 }]}>
            <View style={styles.avatar}>
              <Text style={styles.avatarText}>{initials}</Text>
            </View>
            <Text style={styles.footerText} numberOfLines={1}>
              {user.name}
            </Text>
          </Pressable>
        </View>
      </Animated.View>

      <Modal visible={!!renaming} transparent animationType="fade" onRequestClose={() => setRenaming(null)}>
        <View style={styles.modalWrap}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>Rename chat</Text>
            <TextInput style={styles.modalInput} value={draftTitle} onChangeText={setDraftTitle} autoFocus selectTextOnFocus maxLength={80} placeholder="Chat title" placeholderTextColor={colors.textFaint} />
            <View style={styles.modalActions}>
              <Pressable onPress={() => setRenaming(null)} style={styles.modalBtn}>
                <Text style={styles.modalCancel}>Cancel</Text>
              </Pressable>
              <Pressable
                onPress={() => {
                  if (renaming && draftTitle.trim()) onRename(renaming.id, draftTitle);
                  setRenaming(null);
                }}
                style={[styles.modalBtn, styles.modalSave]}
              >
                <Text style={styles.modalSaveText}>Save</Text>
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  scrim: { ...StyleSheet.absoluteFill, backgroundColor: 'rgba(6,14,32,0.45)' },
  drawer: { position: 'absolute', top: 0, bottom: 0, left: 0, backgroundColor: '#fff', paddingHorizontal: 14, shadowColor: '#000', shadowOpacity: 0.25, shadowRadius: 20, elevation: 16 },
  top: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 },
  brand: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  logo: { width: 38, height: 38, borderRadius: 12, alignItems: 'center', justifyContent: 'center', backgroundColor: '#fff', borderWidth: 1, borderColor: colors.border },
  brandText: { fontSize: 19, fontWeight: '800', color: colors.text, letterSpacing: -0.3 },
  iconBtn: { width: 38, height: 38, borderRadius: 19, alignItems: 'center', justifyContent: 'center' },
  newChat: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 14, paddingVertical: 12, borderRadius: radius.md, borderWidth: 1, borderColor: colors.border, backgroundColor: '#FAFBFD', marginBottom: 12 },
  newChatText: { fontSize: 15, fontWeight: '600', color: colors.text },
  search: { flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: '#F1F4F9', borderRadius: radius.md, paddingHorizontal: 12, height: 42, marginBottom: 6 },
  searchInput: { flex: 1, fontSize: 14.5, color: colors.text, paddingVertical: 0 },
  groupTitle: { fontSize: 12, fontWeight: '700', color: colors.textFaint, marginTop: 16, marginBottom: 6, marginLeft: 6, letterSpacing: 0.4 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 8, paddingHorizontal: 10, paddingVertical: 10, borderRadius: 12 },
  rowActive: { backgroundColor: colors.primarySoft },
  rowTitle: { fontSize: 14.5, color: colors.text },
  scanTag: { flexDirection: 'row', alignItems: 'center', gap: 4, marginTop: 3 },
  scanTagText: { fontSize: 11.5, color: colors.primary, fontWeight: '600', flexShrink: 1 },
  empty: { alignItems: 'center', gap: 8, paddingVertical: 40 },
  emptyText: { fontSize: 13.5, color: colors.textMuted, textAlign: 'center' },
  footer: { flexDirection: 'row', gap: 8, borderTopWidth: 1, borderTopColor: colors.border, paddingTop: 10 },
  footerBtn: { flex: 1, flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 10, paddingVertical: 10, borderRadius: 12 },
  footerText: { fontSize: 14, fontWeight: '600', color: colors.text, flexShrink: 1 },
  avatar: { width: 28, height: 28, borderRadius: 14, backgroundColor: colors.primary, alignItems: 'center', justifyContent: 'center' },
  avatarText: { color: '#fff', fontSize: 11, fontWeight: '800' },
  modalWrap: { flex: 1, backgroundColor: 'rgba(6,14,32,0.5)', alignItems: 'center', justifyContent: 'center', padding: 28 },
  modalCard: { width: '100%', backgroundColor: '#fff', borderRadius: radius.lg, padding: 18 },
  modalTitle: { fontSize: 17, fontWeight: '700', color: colors.text, marginBottom: 12 },
  modalInput: { borderWidth: 1, borderColor: colors.border, borderRadius: radius.md, paddingHorizontal: 12, height: 48, fontSize: 15, color: colors.text, backgroundColor: '#FAFBFD' },
  modalActions: { flexDirection: 'row', justifyContent: 'flex-end', gap: 10, marginTop: 16 },
  modalBtn: { paddingHorizontal: 16, paddingVertical: 10, borderRadius: radius.pill },
  modalCancel: { color: colors.textMuted, fontWeight: '600', fontSize: 15 },
  modalSave: { backgroundColor: colors.primary },
  modalSaveText: { color: '#fff', fontWeight: '700', fontSize: 15 },
});
