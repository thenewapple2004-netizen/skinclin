import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import { router } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { useRef, useState, type ReactNode } from 'react';

import { useKeyboard } from '@/hooks/useKeyboard';
import { ActivityIndicator, Alert, KeyboardAvoidingView, Pressable, ScrollView, StyleSheet, Text, TextInput, View, type HostInstance, type ScrollViewInstance, type TextInputProps } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { CompanyLogo } from '@/components/CompanyBadge';
import { Disclaimer, type IconName } from '@/components/ui';
import { useApp } from '@/store/AppStore';
import { colors, gradients, radius, shadow } from '@/theme';
import type { Role } from '@/types';

type Mode = 'signin' | 'signup';

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export default function AuthScreen() {
  const { cloud, signIn, signUp, resetPassword } = useApp();
  const [mode, setMode] = useState<Mode>('signin');
  const [role, setRole] = useState<Role>('patient');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [licence, setLicence] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [consent, setConsent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const signup = mode === 'signup';
  const scroll = useRef<ScrollViewInstance>(null);
  const keyboard = useKeyboard();

  /** Scroll a tapped field above the keyboard (Android does not do this itself in edge-to-edge mode). */
  const reveal = (node: HostInstance | null) => {
    const inner = scroll.current?.getInnerViewNode();
    if (!node || !inner) return;
    setTimeout(() => node.measureLayout(inner, (_x, y) => scroll.current?.scrollTo({ y: Math.max(0, y - 140), animated: true }), () => undefined), 300);
  };

  function switchMode(m: Mode) {
    setMode(m);
    setError(null);
    setInfo(null);
  }

  function validate(): string | null {
    if (signup && name.trim().length < 2) return 'Please enter your full name.';
    if (!EMAIL_RE.test(email.trim())) return 'Please enter a valid email address.';
    if (signup && role === 'clinician' && licence.trim().length < 4) return 'Please enter your medical licence number.';
    if (password.length < 8) return 'Password must be at least 8 characters.';
    if (signup && !consent) return 'Please accept the terms and consent to image processing.';
    return null;
  }

  async function submit() {
    const problem = validate();
    setError(problem);
    setInfo(null);
    if (problem) return;
    setBusy(true);
    try {
      if (signup) {
        const { needsConfirmation } = await signUp({ name, email, password, role, licence: role === 'clinician' ? licence.trim() : undefined });
        if (needsConfirmation) {
          setMode('signin');
          setPassword('');
          setInfo('Account created. We sent a confirmation link to your email. Confirm it, then sign in.');
          return;
        }
      } else {
        await signIn(email, password);
      }
      router.replace('/home');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong. Please try again.');
    } finally {
      setBusy(false);
    }
  }

  async function forgotPassword() {
    setInfo(null);
    if (!EMAIL_RE.test(email.trim())) {
      setError('Enter your email address above, then tap "Forgot password?".');
      return;
    }
    setError(null);
    setBusy(true);
    try {
      await resetPassword(email);
      // Same message whether or not the address has an account, so accounts can't be probed.
      setInfo('If an account exists for this email, a password reset link is on its way.');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not send the reset email.');
    } finally {
      setBusy(false);
    }
  }

  const comingSoon = (what: string) => Alert.alert(what, 'This sign-in option is coming soon. Please use email and password for now.');

  return (
    <View style={{ flex: 1, backgroundColor: colors.navyDeep }}>
      <StatusBar style="light" />
      <LinearGradient colors={gradients.hero} style={StyleSheet.absoluteFill} />
      <View style={[styles.glow, { top: -80, right: -60, backgroundColor: '#2563EB' }]} />
      <View style={[styles.glow, { top: 120, left: -120, backgroundColor: '#0EA5A4', opacity: 0.18 }]} />

      <SafeAreaView style={{ flex: 1 }}>
        <KeyboardAvoidingView style={{ flex: 1 }} behavior="padding">
        <ScrollView ref={scroll} contentContainerStyle={[styles.scroll, keyboard.visible && styles.scrollTyping]} keyboardShouldPersistTaps="handled">
          <View style={styles.brandRow}>
            <LinearGradient colors={gradients.brand} style={styles.logo}>
              <Ionicons name="scan" size={22} color="#fff" />
            </LinearGradient>
            <Text style={styles.brand}>
              SkinClin<Text style={{ color: '#5EEAD4' }}> AI</Text>
            </Text>
            <View style={styles.company}>
              <CompanyLogo width={92} />
            </View>
          </View>

          {!keyboard.visible && (
            <>
          <Text style={styles.hero}>{signup ? 'Create your account' : 'Skin insights,\nexplained clearly.'}</Text>
          <Text style={styles.heroSub}>
            AI-assisted skin screening with visual explanations, built for patients and clinicians.
          </Text>

            </>
          )}

          <View style={styles.sheet}>
            <View style={styles.segment}>
              {(['signin', 'signup'] as Mode[]).map((m) => (
                <Pressable key={m} onPress={() => switchMode(m)} style={[styles.segBtn, mode === m && styles.segActive]}>
                  <Text style={[styles.segText, mode === m && styles.segTextActive]}>
                    {m === 'signin' ? 'Sign in' : 'Create account'}
                  </Text>
                </Pressable>
              ))}
            </View>

            <Text style={styles.label}>I am a</Text>
            <View style={styles.roleRow}>
              <RoleCard icon="person-outline" title="Patient" sub="Personal skin care" active={role === 'patient'} onPress={() => setRole('patient')} />
              <RoleCard icon="medkit-outline" title="Clinician" sub="Dermatology practice" active={role === 'clinician'} onPress={() => setRole('clinician')} />
            </View>

            {signup && (
              <Field onReveal={reveal} icon="person-outline" placeholder="Full name" value={name} onChangeText={setName} autoCapitalize="words" textContentType="name" />
            )}
            <Field onReveal={reveal}
              icon="mail-outline"
              placeholder="Email address"
              value={email}
              onChangeText={setEmail}
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="email-address"
              textContentType="emailAddress"
            />
            {signup && role === 'clinician' && (
              <Field onReveal={reveal} icon="id-card-outline" placeholder="Medical licence number" value={licence} onChangeText={setLicence} autoCapitalize="characters" />
            )}
            <Field onReveal={reveal}
              icon="lock-closed-outline"
              placeholder="Password (min. 8 characters)"
              value={password}
              onChangeText={setPassword}
              secureTextEntry={!showPassword}
              autoCapitalize="none"
              textContentType={signup ? 'newPassword' : 'password'}
              onSubmitEditing={submit}
              trailing={
                <Pressable onPress={() => setShowPassword((v) => !v)} hitSlop={10}>
                  <Ionicons name={showPassword ? 'eye-outline' : 'eye-off-outline'} size={18} color={colors.textFaint} />
                </Pressable>
              }
            />

            {!signup && (
              <Pressable onPress={forgotPassword} style={{ alignSelf: 'flex-end' }} disabled={busy}>
                <Text style={styles.forgot}>Forgot password?</Text>
              </Pressable>
            )}
            {signup && (
              <Pressable style={styles.consent} onPress={() => setConsent((v) => !v)}>
                <View style={[styles.checkbox, !consent && styles.checkboxOff]}>
                  {consent && <Ionicons name="checkmark" size={14} color="#fff" />}
                </View>
                <Text style={styles.consentText}>
                  I agree to the <Text style={styles.link}>Terms</Text>, <Text style={styles.link}>Privacy Policy</Text> and
                  consent to processing of my health images.
                </Text>
              </Pressable>
            )}

            {info && (
              <View style={styles.info}>
                <Ionicons name="checkmark-circle" size={16} color={colors.success} />
                <Text style={styles.infoText}>{info}</Text>
              </View>
            )}
            {error && (
              <View style={styles.error}>
                <Ionicons name="alert-circle" size={16} color={colors.danger} />
                <Text style={styles.errorText}>{error}</Text>
              </View>
            )}

            <Pressable onPress={submit} disabled={busy} style={({ pressed }) => [{ marginTop: 18, borderRadius: radius.md, opacity: pressed || busy ? 0.85 : 1 }, shadow.lifted]}>
              <LinearGradient colors={gradients.brand} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={styles.submit}>
                {busy ? (
                  <ActivityIndicator color="#fff" />
                ) : (
                  <>
                    <Text style={styles.submitText}>{signup ? 'Create account' : 'Sign in'}</Text>
                    <Ionicons name="arrow-forward" size={18} color="#fff" />
                  </>
                )}
              </LinearGradient>
            </Pressable>

            <View style={styles.dividerRow}>
              <View style={styles.divider} />
              <Text style={styles.dividerText}>or continue with</Text>
              <View style={styles.divider} />
            </View>

            <View style={styles.socialRow}>
              <SocialButton icon="logo-google" label="Google" onPress={() => comingSoon('Google sign-in')} />
              <SocialButton icon="logo-apple" label="Apple" onPress={() => comingSoon('Apple sign-in')} />
            </View>

            <View style={{ marginTop: 18 }}>
              <Disclaimer
                text={
                  cloud
                    ? 'Your skin photos never leave this device. Only analysis results sync to your secure account.'
                    : 'Demo mode: accounts are stored on this device only and passwords are not verified.'
                }
              />
            </View>
          </View>
        </ScrollView>
        </KeyboardAvoidingView>
      </SafeAreaView>
    </View>
  );
}

function RoleCard({ icon, title, sub, active, onPress }: { icon: IconName; title: string; sub: string; active: boolean; onPress: () => void }) {
  return (
    <Pressable onPress={onPress} style={[styles.role, active && styles.roleActive]}>
      <View style={[styles.roleIcon, { backgroundColor: active ? colors.primary : '#EEF2F8' }]}>
        <Ionicons name={icon} size={18} color={active ? '#fff' : colors.textMuted} />
      </View>
      <Text style={styles.roleTitle}>{title}</Text>
      <Text style={styles.roleSub}>{sub}</Text>
      {active && <Ionicons name="checkmark-circle" size={18} color={colors.primary} style={{ position: 'absolute', top: 10, right: 10 }} />}
    </Pressable>
  );
}

function Field({ icon, trailing, onReveal, ...input }: TextInputProps & { icon: IconName; trailing?: ReactNode; onReveal?: (node: HostInstance | null) => void }) {
  const ref = useRef<HostInstance>(null);
  return (
    <View ref={ref} style={styles.field}>
      <Ionicons name={icon} size={18} color={colors.textFaint} />
      <TextInput
        style={styles.input}
        placeholderTextColor={colors.textFaint}
        {...input}
        onFocus={(e) => {
          input.onFocus?.(e);
          onReveal?.(ref.current);
        }}
      />
      {trailing}
    </View>
  );
}

function SocialButton({ icon, label, onPress }: { icon: IconName; label: string; onPress: () => void }) {
  return (
    <Pressable style={styles.social} onPress={onPress}>
      <Ionicons name={icon} size={18} color={colors.text} />
      <Text style={styles.socialText}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  glow: { position: 'absolute', width: 260, height: 260, borderRadius: 130, opacity: 0.25 },
  scroll: { paddingHorizontal: 20, paddingBottom: 32, paddingTop: 12 },
  scrollTyping: { paddingTop: 4, paddingBottom: 12 },
  brandRow: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  logo: { width: 40, height: 40, borderRadius: 12, alignItems: 'center', justifyContent: 'center' },
  brand: { color: '#fff', fontSize: 20, fontWeight: '800', letterSpacing: -0.3, flex: 1 },
  company: { backgroundColor: '#fff', borderRadius: 10, paddingHorizontal: 8, paddingVertical: 6 },
  hero: { color: '#fff', fontSize: 30, fontWeight: '800', marginTop: 28, letterSpacing: -0.6, lineHeight: 36 },
  heroSub: { color: '#B6C6E6', fontSize: 15, lineHeight: 22, marginTop: 10, marginBottom: 24 },
  sheet: { backgroundColor: colors.surface, borderRadius: radius.xl, padding: 18 },
  segment: { flexDirection: 'row', backgroundColor: '#EEF2F8', borderRadius: radius.md, padding: 4, marginBottom: 18 },
  segBtn: { flex: 1, paddingVertical: 10, borderRadius: 11, alignItems: 'center' },
  segActive: { backgroundColor: colors.surface, shadowColor: '#000', shadowOpacity: 0.08, shadowRadius: 6, shadowOffset: { width: 0, height: 2 }, elevation: 2 },
  segText: { fontSize: 14, fontWeight: '600', color: colors.textMuted },
  segTextActive: { color: colors.text },
  label: { fontSize: 13, fontWeight: '600', color: colors.textMuted, marginBottom: 8 },
  roleRow: { flexDirection: 'row', gap: 10, marginBottom: 16 },
  role: { flex: 1, borderWidth: 1.5, borderColor: colors.border, borderRadius: radius.md, padding: 12 },
  roleActive: { borderColor: colors.primary, backgroundColor: colors.primarySoft },
  roleIcon: { width: 34, height: 34, borderRadius: 10, alignItems: 'center', justifyContent: 'center', marginBottom: 8 },
  roleTitle: { fontSize: 15, fontWeight: '700', color: colors.text },
  roleSub: { fontSize: 12, color: colors.textMuted, marginTop: 2 },
  field: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    height: 52,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: '#FAFBFD',
    paddingHorizontal: 14,
    marginBottom: 12,
  },
  input: { flex: 1, fontSize: 15, color: colors.text },
  forgot: { color: colors.primary, fontWeight: '600', fontSize: 13 },
  checkboxOff: { backgroundColor: '#fff', borderWidth: 1.5, borderColor: colors.textFaint },
  error: { flexDirection: 'row', gap: 8, alignItems: 'center', backgroundColor: colors.dangerSoft, borderRadius: radius.sm, padding: 10, marginTop: 14 },
  info: { flexDirection: 'row', gap: 8, alignItems: 'center', backgroundColor: colors.successSoft, borderRadius: radius.sm, padding: 10, marginTop: 14 },
  infoText: { flex: 1, color: '#166534', fontSize: 13, fontWeight: '500' },
  errorText: { flex: 1, color: colors.danger, fontSize: 13, fontWeight: '500' },
  submit: { height: 54, borderRadius: radius.md, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8 },
  submitText: { color: '#fff', fontSize: 16, fontWeight: '700', letterSpacing: 0.2 },
  consent: { flexDirection: 'row', gap: 10, alignItems: 'flex-start', marginTop: 4 },
  checkbox: { width: 20, height: 20, borderRadius: 6, backgroundColor: colors.primary, alignItems: 'center', justifyContent: 'center', marginTop: 1 },
  consentText: { flex: 1, fontSize: 12.5, lineHeight: 18, color: colors.textMuted },
  link: { color: colors.primary, fontWeight: '600' },
  dividerRow: { flexDirection: 'row', alignItems: 'center', gap: 10, marginVertical: 18 },
  divider: { flex: 1, height: 1, backgroundColor: colors.border },
  dividerText: { fontSize: 12, color: colors.textFaint },
  socialRow: { flexDirection: 'row', gap: 10 },
  social: {
    flex: 1,
    height: 48,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  socialText: { fontSize: 14, fontWeight: '600', color: colors.text },
});
