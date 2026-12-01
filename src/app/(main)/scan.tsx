import { Ionicons } from '@expo/vector-icons';
import { CameraView, useCameraPermissions, type CameraType } from 'expo-camera';
import * as ImagePicker from 'expo-image-picker';
import { router, useIsFocused } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, Animated, Easing, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { SAMPLE_URIS, ScanImage } from '@/components/ScanImage';
import { type IconName } from '@/components/ui';
import { AnalysisRejected, ModelUnavailable, preloadModel } from '@/services/analysis';
import { MODE_LABEL, routeAnalysis } from '@/services/hybrid/router';
import { runHybridAnalysis } from '@/services/hybrid/run';
import { persistImage } from '@/services/images';
import { useApp } from '@/store/AppStore';
import { colors, gradients, radius } from '@/theme';
import type { AnalysisIntent, AnalysisMode, BodyArea } from '@/types';
import { newId } from '@/utils';
import { LinearGradient } from 'expo-linear-gradient';

const AREAS: BodyArea[] = ['Face', 'Arm', 'Back', 'Leg', 'Other'];
const SAMPLE_LABELS: Record<string, string> = { 'sample:eczema': 'Eczema patch', 'sample:nevus': 'Pigmented mole', 'sample:acne': 'Acne' };
const INTENTS: { value: AnalysisIntent; label: string }[] = [
  { value: 'auto', label: 'Auto' },
  { value: 'skin_health', label: 'Skin concern' },
  { value: 'cosmetic', label: 'Cosmetic' },
  { value: 'combined', label: 'Both' },
];
const MODES: AnalysisMode[] = ['skin_health', 'cosmetic', 'combined'];
const STEPS: Record<AnalysisMode, string[]> = {
  skin_health: ['Checking image quality', 'Running AI model on device', 'Generating explanation heatmap', 'Preparing your report'],
  cosmetic: ['Checking image quality', 'Running cosmetic analysis', 'Preparing your report'],
  combined: ['Checking image quality', 'Running AI model on device', 'Running cosmetic analysis', 'Preparing your report'],
};

const checks: { icon: IconName; label: string }[] = [
  { icon: 'sunny-outline', label: 'Good light' },
  { icon: 'scan-outline', label: 'In focus' },
  { icon: 'resize-outline', label: '10–15 cm' },
];

export default function ScanScreen() {
  const { addScan } = useApp();
  const focused = useIsFocused();
  const [permission, requestPermission] = useCameraPermissions();
  const camera = useRef<CameraView>(null);
  const [ready, setReady] = useState(false);
  const [facing, setFacing] = useState<CameraType>('back');
  const [torch, setTorch] = useState(false);
  const [area, setArea] = useState<BodyArea>('Arm');
  const [intent, setIntent] = useState<AnalysisIntent>('auto');
  const [analyzing, setAnalyzing] = useState<{ uri: string; mode: AnalysisMode } | null>(null);
  const [choosing, setChoosing] = useState<string | null>(null); // image uri waiting for a manual analysis choice

  const close = () => router.navigate('/home');

  useEffect(preloadModel, []);

  function analyze(uri: string) {
    // The router cannot tell what is wanted (e.g. a face photo on Auto): let the user choose.
    if (routeAnalysis({ bodyArea: area, intent }).uncertain) setChoosing(uri);
    else run(uri, intent);
  }

  async function run(uri: string, chosen: AnalysisIntent) {
    setChoosing(null);
    setAnalyzing({ uri, mode: routeAnalysis({ bodyArea: area, intent: chosen }).mode });
    setTorch(false);
    try {
      const id = newId();
      const [result, imageUri] = await Promise.all([runHybridAnalysis(uri, { bodyArea: area, intent: chosen }), persistImage(uri, id)]);
      await addScan({ ...result, id, imageUri, bodyArea: area, createdAt: Date.now() });
      router.replace(`/result/${id}`);
    } catch (e) {
      if (e instanceof AnalysisRejected) Alert.alert('Photo not clear enough', e.message);
      else if (e instanceof ModelUnavailable) Alert.alert('AI model not available', e.message);
      else Alert.alert('Analysis failed', e instanceof Error ? e.message : 'Please try again with another photo.');
    } finally {
      setAnalyzing(null);
    }
  }

  async function capture() {
    if (!camera.current || !ready) return;
    try {
      const photo = await camera.current.takePictureAsync({ quality: 0.85 });
      if (photo?.uri) analyze(photo.uri);
    } catch {
      Alert.alert('Camera error', 'Could not take a photo. Please try again.');
    }
  }

  async function pickFromGallery() {
    const res = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 0.9, allowsEditing: true, aspect: [1, 1] });
    if (!res.canceled && res.assets[0]) analyze(res.assets[0].uri);
  }

  function pickSample() {
    // Android alerts fit three buttons, so the three samples are the buttons; tap outside to cancel.
    Alert.alert('Try a sample image', 'Use a demo photo to test the analysis flow.', SAMPLE_URIS.map((uri) => ({ text: SAMPLE_LABELS[uri], onPress: () => analyze(uri) })), { cancelable: true });
  }

  if (analyzing) return <Analyzing uri={analyzing.uri} steps={STEPS[analyzing.mode]} />;

  const granted = permission?.granted;

  return (
    <View style={styles.root}>
      <StatusBar style="light" />
      {granted && focused ? (
        <CameraView ref={camera} style={StyleSheet.absoluteFill} facing={facing} enableTorch={torch} onCameraReady={() => setReady(true)} />
      ) : (
        <LinearGradient colors={gradients.hero} style={StyleSheet.absoluteFill} />
      )}
      <View style={styles.dim} pointerEvents="none" />

      <SafeAreaView style={{ flex: 1 }}>
        <View style={styles.topBar}>
          <Pressable onPress={close} style={styles.glassBtn}>
            <Ionicons name="close" size={22} color="#fff" />
          </Pressable>
          <View style={styles.modeChip}>
            <View style={[styles.liveDot, !granted && { backgroundColor: colors.textFaint }]} />
            <Text style={styles.modeText}>AI Scan{granted ? ' · Live' : ''}</Text>
          </View>
          <Pressable onPress={() => setTorch((t) => !t)} style={[styles.glassBtn, torch && { backgroundColor: '#FDE68A' }]} disabled={!granted}>
            <Ionicons name={torch ? 'flash' : 'flash-outline'} size={20} color={torch ? colors.navy : '#fff'} />
          </Pressable>
        </View>

        <View style={styles.center}>
          {permission && !granted ? (
            <View style={styles.permission}>
              <Ionicons name="camera-outline" size={40} color="#5EEAD4" />
              <Text style={styles.permTitle}>Camera access needed</Text>
              <Text style={styles.permSub}>SkinClin uses your camera to photograph the skin area. Photos stay on your device.</Text>
              <Pressable onPress={requestPermission} style={styles.permBtn}>
                <Text style={styles.permBtnText}>Allow camera</Text>
              </Pressable>
            </View>
          ) : (
            <>
              <View style={styles.hint}>
                <Ionicons name="information-circle" size={16} color="#5EEAD4" />
                <Text style={styles.hintText}>Centre the skin area inside the frame</Text>
              </View>
              <View style={styles.frame}>
                <View style={[styles.corner, styles.tl]} />
                <View style={[styles.corner, styles.tr]} />
                <View style={[styles.corner, styles.bl]} />
                <View style={[styles.corner, styles.br]} />
                {!ready && granted && <ActivityIndicator color="#5EEAD4" />}
              </View>
              <View style={styles.checks}>
                {checks.map((c) => (
                  <View key={c.label} style={styles.check}>
                    <Ionicons name={c.icon} size={14} color="#34D399" />
                    <Text style={styles.checkText}>{c.label}</Text>
                  </View>
                ))}
              </View>
            </>
          )}
        </View>

        <View style={styles.bottom}>
          <View style={[styles.areaRow, { marginBottom: 10 }]}>
            {INTENTS.map((o) => (
              <Pressable key={o.value} onPress={() => setIntent(o.value)} style={[styles.area, o.value === intent && styles.areaActive]}>
                <Text style={[styles.areaText, o.value === intent && styles.areaTextActive]}>{o.label}</Text>
              </Pressable>
            ))}
          </View>
          <View style={styles.areaRow}>
            {AREAS.map((a) => (
              <Pressable key={a} onPress={() => setArea(a)} style={[styles.area, a === area && styles.areaActive]}>
                <Text style={[styles.areaText, a === area && styles.areaTextActive]}>{a}</Text>
              </Pressable>
            ))}
          </View>

          <View style={styles.controls}>
            <Pressable style={styles.sideBtn} onPress={pickFromGallery}>
              <Ionicons name="images-outline" size={22} color="#fff" />
              <Text style={styles.sideText}>Gallery</Text>
            </Pressable>
            <Pressable onPress={capture} disabled={!granted || !ready} style={[styles.shutterOuter, (!granted || !ready) && { opacity: 0.4 }]}>
              <View style={styles.shutterInner} />
            </Pressable>
            <Pressable style={styles.sideBtn} onPress={() => setFacing((f) => (f === 'back' ? 'front' : 'back'))} disabled={!granted}>
              <Ionicons name="camera-reverse-outline" size={22} color="#fff" />
              <Text style={styles.sideText}>Flip</Text>
            </Pressable>
          </View>
          <Pressable onPress={pickSample}>
            <Text style={styles.sample}>No skin condition to test? Try a sample image</Text>
          </Pressable>
        </View>
      </SafeAreaView>

      {choosing && (
        <View style={styles.chooserWrap}>
          <View style={styles.chooser}>
            <Text style={styles.chooserTitle}>What should we analyse?</Text>
            <Text style={styles.chooserSub}>{routeAnalysis({ bodyArea: area, intent }).reasons[0]} Choose the analysis to run.</Text>
            {MODES.map((m) => (
              <Pressable key={m} onPress={() => run(choosing, m)} style={styles.chooserBtn}>
                <Text style={styles.chooserBtnText}>{MODE_LABEL[m]}</Text>
              </Pressable>
            ))}
            <Pressable onPress={() => setChoosing(null)} hitSlop={8}>
              <Text style={styles.chooserCancel}>Cancel</Text>
            </Pressable>
          </View>
        </View>
      )}
    </View>
  );
}

function Analyzing({ uri, steps }: { uri: string; steps: string[] }) {
  const [step, setStep] = useState(0);
  const [sweep] = useState(() => new Animated.Value(0));

  useEffect(() => {
    const loop = Animated.loop(Animated.timing(sweep, { toValue: 1, duration: 1400, easing: Easing.inOut(Easing.quad), useNativeDriver: true }));
    loop.start();
    const timer = setInterval(() => setStep((s) => Math.min(s + 1, steps.length - 1)), 500);
    return () => {
      loop.stop();
      clearInterval(timer);
    };
  }, [sweep, steps.length]);

  return (
    <View style={[styles.root, { justifyContent: 'center', alignItems: 'center' }]}>
      <StatusBar style="light" />
      <LinearGradient colors={gradients.hero} style={StyleSheet.absoluteFill} />
      <View style={styles.preview}>
        <ScanImage uri={uri} width="100%" height="100%" />
        <Animated.View
          style={[styles.sweep, { transform: [{ translateY: sweep.interpolate({ inputRange: [0, 1], outputRange: [0, 260] }) }] }]}
        />
      </View>
      <Text style={styles.analyzingTitle}>Analyzing your skin…</Text>
      <View style={{ gap: 10, marginTop: 18 }}>
        {steps.map((s, i) => (
          <View key={s} style={styles.stepRow}>
            {i < step ? (
              <Ionicons name="checkmark-circle" size={18} color="#34D399" />
            ) : i === step ? (
              <ActivityIndicator size="small" color="#5EEAD4" />
            ) : (
              <Ionicons name="ellipse-outline" size={18} color="#5B6B8C" />
            )}
            <Text style={[styles.stepLabel, i > step && { color: '#5B6B8C' }]}>{s}</Text>
          </View>
        ))}
      </View>
    </View>
  );
}

const C = 34;
const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' },
  dim: { ...StyleSheet.absoluteFill, backgroundColor: 'rgba(5,12,30,0.18)' },
  topBar: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 20, paddingTop: 8 },
  glassBtn: { width: 42, height: 42, borderRadius: 21, backgroundColor: 'rgba(255,255,255,0.15)', alignItems: 'center', justifyContent: 'center' },
  modeChip: { flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: 'rgba(255,255,255,0.15)', paddingHorizontal: 14, paddingVertical: 8, borderRadius: radius.pill },
  liveDot: { width: 8, height: 8, borderRadius: 4, backgroundColor: '#F87171' },
  modeText: { color: '#fff', fontWeight: '700', fontSize: 13 },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center' },
  hint: { flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: 'rgba(6,16,40,0.7)', paddingHorizontal: 14, paddingVertical: 8, borderRadius: radius.pill, marginBottom: 18 },
  hintText: { color: '#fff', fontSize: 13, fontWeight: '600' },
  frame: { width: '82%', aspectRatio: 1, borderRadius: 28, alignItems: 'center', justifyContent: 'center' },
  corner: { position: 'absolute', width: C, height: C, borderColor: '#5EEAD4' },
  tl: { top: 0, left: 0, borderTopWidth: 4, borderLeftWidth: 4, borderTopLeftRadius: 24 },
  tr: { top: 0, right: 0, borderTopWidth: 4, borderRightWidth: 4, borderTopRightRadius: 24 },
  bl: { bottom: 0, left: 0, borderBottomWidth: 4, borderLeftWidth: 4, borderBottomLeftRadius: 24 },
  br: { bottom: 0, right: 0, borderBottomWidth: 4, borderRightWidth: 4, borderBottomRightRadius: 24 },
  checks: { flexDirection: 'row', gap: 10, marginTop: 18 },
  check: { flexDirection: 'row', alignItems: 'center', gap: 5, backgroundColor: 'rgba(6,16,40,0.6)', paddingHorizontal: 10, paddingVertical: 6, borderRadius: radius.pill },
  checkText: { color: '#E2E8F0', fontSize: 12, fontWeight: '600' },
  permission: { alignItems: 'center', paddingHorizontal: 36, gap: 8 },
  permTitle: { color: '#fff', fontSize: 20, fontWeight: '800', marginTop: 6 },
  permSub: { color: '#B6C6E6', fontSize: 14, textAlign: 'center', lineHeight: 20 },
  permBtn: { backgroundColor: '#fff', paddingHorizontal: 22, paddingVertical: 12, borderRadius: radius.pill, marginTop: 10 },
  permBtnText: { color: colors.navy, fontWeight: '700', fontSize: 15 },
  bottom: { paddingHorizontal: 20, paddingBottom: 12 },
  areaRow: { flexDirection: 'row', justifyContent: 'center', gap: 8, marginBottom: 22 },
  area: { paddingHorizontal: 14, paddingVertical: 7, borderRadius: radius.pill, backgroundColor: 'rgba(255,255,255,0.14)' },
  areaActive: { backgroundColor: '#fff' },
  areaText: { color: '#E2E8F0', fontSize: 13, fontWeight: '600' },
  areaTextActive: { color: colors.navy },
  controls: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-around' },
  sideBtn: { alignItems: 'center', gap: 4, width: 64 },
  sideText: { color: '#E2E8F0', fontSize: 11, fontWeight: '600' },
  shutterOuter: { width: 82, height: 82, borderRadius: 41, borderWidth: 4, borderColor: '#fff', alignItems: 'center', justifyContent: 'center' },
  shutterInner: { width: 64, height: 64, borderRadius: 32, backgroundColor: '#fff' },
  sample: { color: '#9DB4E0', fontSize: 12.5, textAlign: 'center', marginTop: 16, textDecorationLine: 'underline' },
  preview: { width: 260, height: 260, borderRadius: 28, overflow: 'hidden', borderWidth: 3, borderColor: '#5EEAD4' },
  sweep: { position: 'absolute', left: 0, right: 0, top: 0, height: 3, backgroundColor: '#5EEAD4', shadowColor: '#5EEAD4', shadowOpacity: 0.9, shadowRadius: 10, elevation: 6 },
  analyzingTitle: { color: '#fff', fontSize: 20, fontWeight: '800', marginTop: 28 },
  stepRow: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  stepLabel: { color: '#E2E8F0', fontSize: 14, fontWeight: '500' },
  chooserWrap: { ...StyleSheet.absoluteFill, backgroundColor: 'rgba(5,12,30,0.6)', alignItems: 'center', justifyContent: 'center', padding: 24 },
  chooser: { width: '100%', maxWidth: 380, backgroundColor: colors.surface, borderRadius: radius.lg, padding: 20, gap: 10 },
  chooserTitle: { fontSize: 18, fontWeight: '800', color: colors.text },
  chooserSub: { fontSize: 14, color: colors.textMuted, lineHeight: 20, marginBottom: 4 },
  chooserBtn: { backgroundColor: colors.primarySoft, borderRadius: radius.md, paddingVertical: 13, alignItems: 'center' },
  chooserBtnText: { color: colors.primaryDark, fontSize: 15, fontWeight: '700' },
  chooserCancel: { color: colors.textMuted, fontSize: 14, fontWeight: '600', textAlign: 'center', marginTop: 4 },
});
