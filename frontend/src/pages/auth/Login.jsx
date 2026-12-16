import { useState } from 'react';
import { Link, Navigate } from 'react-router-dom';
import { 
  Eye, 
  EyeOff, 
  Mail, 
  Lock, 
  Loader2, 
  UserRound, 
  Building2,
  AudioWaveform, 
  Activity, 
  FileText, 
  AlertCircle, 
  FlaskConical,
  Sparkles,
  ShieldAlert,
  LogIn,
  UserPlus,
  BookOpen,
  ArrowRight,
  Stethoscope,
  ShieldCheck
} from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { ROLE_HOME } from '../../config/config';
import Logo from '../../components/common/Logo';
import WaveformMotif from '../../components/common/WaveformMotif';

function friendlyMessage(err, mode) {
  if (err.kind === 'network' || err.kind === 'config') return err.message;
  if (err.status === 401) return 'Invalid email/username or password.';
  if (err.status === 403) return 'This account is currently inactive. Contact your system administrator.';
  if (err.status === 400) {
    if (err.message && !err.message.startsWith('Request failed')) return err.message;
    return mode === 'register'
      ? 'Please check the highlighted registration details and try again.'
      : 'Invalid email/username or password.';
  }
  if (err.status >= 500) return 'The server encountered an error. Please try again shortly.';
  return err.message || 'Something went wrong. Please try again.';
}

export default function Login({ initialMode = 'login' }) {
  const { user, login, register } = useAuth();
  const [mode, setMode] = useState(initialMode); // 'login' | 'register'

  // Shared / Sign-In state
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);

  // Sign-Up state
  const [username, setUsername] = useState('');
  const [signupEmail, setSignupEmail] = useState('');
  const [firstName, setFirstName] = useState('');
  const [lastName, setLastName] = useState('');
  const [organization, setOrganization] = useState('');
  const [signupPassword, setSignupPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showSignupPassword, setShowSignupPassword] = useState(false);

  const [errors, setErrors] = useState({});
  const [formError, setFormError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  // If already signed in, navigate to respective dashboard
  if (user) return <Navigate to={ROLE_HOME[user.role] || '/patient/dashboard'} replace />;

  const switchMode = (nextMode) => {
    setMode(nextMode);
    setErrors({});
    setFormError('');
    setSubmitting(false);
  };

  const validateLogin = () => {
    const e = {};
    if (!identifier.trim()) e.identifier = 'Email or username is required.';
    if (!password) e.password = 'Password is required.';
    setErrors(e);
    return Object.keys(e).length === 0;
  };

  const validateRegister = () => {
    const e = {};
    const cleanUser = username.trim();
    const cleanEmail = signupEmail.trim();

    if (!cleanUser) {
      e.username = 'Username is required.';
    } else if (!/^[a-zA-Z0-9._@-]+$/.test(cleanUser)) {
      e.username = 'Use letters, numbers, dots, underscores, or hyphens (no spaces).';
    }

    if (!cleanEmail) {
      e.signupEmail = 'Email address is required.';
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      e.signupEmail = 'Enter a valid email address.';
    }

    if (!signupPassword) {
      e.signupPassword = 'Password is required.';
    } else if (signupPassword.length < 8) {
      e.signupPassword = 'Password must be at least 8 characters.';
    }

    if (!confirmPassword) {
      e.confirmPassword = 'Please confirm your password.';
    } else if (signupPassword !== confirmPassword) {
      e.confirmPassword = 'Passwords do not match.';
    }

    setErrors(e);
    return Object.keys(e).length === 0;
  };

  const handleLoginSubmit = async (ev) => {
    ev.preventDefault();
    setFormError('');
    if (!validateLogin()) return;
    setSubmitting(true);
    try {
      await login(identifier.trim(), password);
    } catch (err) {
      setFormError(friendlyMessage(err, 'login'));
      setSubmitting(false);
    }
  };

  const handleRegisterSubmit = async (ev) => {
    ev.preventDefault();
    setFormError('');
    if (!validateRegister()) return;
    setSubmitting(true);
    try {
      await register({
        username: username.trim(),
        email: signupEmail.trim(),
        password: signupPassword,
        passwordConfirm: confirmPassword,
        firstName: firstName.trim(),
        lastName: lastName.trim(),
        organization: organization.trim(),
      });
    } catch (err) {
      setFormError(friendlyMessage(err, 'register'));
      setSubmitting(false);
    }
  };

  const handleQuickDemoSignIn = async (demoEmail) => {
    setIdentifier(demoEmail);
    setPassword('SecurePassword123!');
    setErrors({});
    setFormError('');
    setSubmitting(true);
    try {
      await login(demoEmail, 'SecurePassword123!');
    } catch (err) {
      setFormError(friendlyMessage(err, 'login'));
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-signature-experience">
      
      {/* LEFT: EDITORIAL BRAND PANEL */}
      <section className="auth-brand-showcase" aria-label="Acoustic Epidemiology Research Information">
        <div className="auth-brand-inner">
          <Logo light={false} />

          <div className="auth-hero-copy">
            <span className="auth-mission-tag">
              <Sparkles size={13} /> Clinical Research Platform
            </span>
            <h1 className="auth-headline">
              Understand respiratory sounds through intelligent acoustic analysis.
            </h1>
            <p className="auth-lead">
              Automated classification of pediatric respiratory auscultation sounds using convolutional neural networks, Butterworth bandpass filtering, and Grad-CAM interpretability.
            </p>
          </div>

          {/* Ambient Waveform Graphic */}
          <div className="auth-waveform-art">
            <WaveformMotif variant="hero" height={80} color="var(--accent-primary)" />
          </div>

          <div className="auth-features-list">
            <div className="auth-feature-item">
              <div className="feature-icon-box">
                <AudioWaveform size={18} />
              </div>
              <div>
                <strong>Acoustic Waveform Analysis</strong>
                <p>128-band Log-Mel Spectrogram representations of chest auscultations.</p>
              </div>
            </div>

            <div className="auth-feature-item">
              <div className="feature-icon-box">
                <Activity size={18} />
              </div>
              <div>
                <strong>Dual Deep-Learning Models</strong>
                <p>Separated sound category (Normal, Wheeze, Crackle) and disease screening.</p>
              </div>
            </div>

            <div className="auth-feature-item">
              <div className="feature-icon-box">
                <FileText size={18} />
              </div>
              <div>
                <strong>Clinician Diagnostic Review</strong>
                <p>Transparent interpretability heatmaps and physician concurrence notes.</p>
              </div>
            </div>
          </div>

          <div className="auth-disclaimer-foot">
            <ShieldAlert size={15} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              Investigational research decision-support aid. AI predictions do not constitute a medical diagnosis and do not replace licensed clinical judgement.
            </span>
          </div>

          <Link to="/atlas" className="auth-explore-atlas-link">
            <BookOpen size={16} />
            <span>Explore SPRSound Acoustic Atlas &amp; 2D-CNN Pipeline</span>
            <ArrowRight size={15} />
          </Link>
        </div>
      </section>

      {/* RIGHT: CLEAN SIGN-IN & SIGN-UP FORM */}
      <main className="auth-form-canvas">
        <div className="auth-card-wrapper">

          {/* Sign In / Sign Up Mode Switcher */}
          <div className="auth-mode-tabs" role="tablist" aria-label="Authentication mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              onClick={() => switchMode('login')}
              className={`auth-mode-tab ${mode === 'login' ? 'active' : ''}`}
            >
              <LogIn size={16} />
              <span>Sign In</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              onClick={() => switchMode('register')}
              className={`auth-mode-tab ${mode === 'register' ? 'active' : ''}`}
            >
              <UserPlus size={16} />
              <span>Sign Up</span>
            </button>
          </div>
          
          <div className="auth-card-header">
            <h2>{mode === 'login' ? 'Sign In to Workspace' : 'Create Your Account'}</h2>
            <p className="auth-card-sub">
              {mode === 'login'
                ? 'Sign in with your username or email — your dashboard opens automatically.'
                : 'Register a new account to upload breath sounds and view AI analysis.'}
            </p>
          </div>

          {formError && (
            <div className="alert alert-error" role="alert">
              <AlertCircle size={16} /> <span>{formError}</span>
            </div>
          )}

          {mode === 'login' ? (
            <>
              {/* Quick Demo Logins */}
              <div className="quick-access-box" role="note">
                <div className="quick-access-title">
                  <span className="quick-access-label">
                    <FlaskConical size={14} /> One-Click Demo Sign In
                  </span>
                  <span className="quick-access-pw">
                    Password: <code>SecurePassword123!</code>
                  </span>
                </div>
                <div className="quick-access-pills">
                  <button 
                    type="button" 
                    disabled={submitting}
                    onClick={() => handleQuickDemoSignIn('doctor@example.com')}
                    className="quick-fill-pill"
                  >
                    <Stethoscope size={13} /> Doctor
                  </button>
                  <button 
                    type="button" 
                    disabled={submitting}
                    onClick={() => handleQuickDemoSignIn('patient@example.com')}
                    className="quick-fill-pill"
                  >
                    <UserRound size={13} /> Patient
                  </button>
                  <button 
                    type="button" 
                    disabled={submitting}
                    onClick={() => handleQuickDemoSignIn('admin@example.com')}
                    className="quick-fill-pill"
                  >
                    <ShieldCheck size={13} /> Admin
                  </button>
                </div>
              </div>

              <form className="auth-form-body" onSubmit={handleLoginSubmit} noValidate>
                {/* Email / Username Input */}
                <div className="field-group">
                  <label htmlFor="auth-email">Email Address or Username</label>
                  <div className="input-with-icon">
                    <Mail size={16} className="input-icon" />
                    <input 
                      id="auth-email"
                      type="text" 
                      autoComplete="username"
                      placeholder="e.g. doctor@example.com or doctor"
                      value={identifier}
                      onChange={(e) => setIdentifier(e.target.value)}
                      className={`input-text ${errors.identifier ? 'has-error' : ''}`}
                    />
                  </div>
                  {errors.identifier && <span className="field-error-msg">{errors.identifier}</span>}
                </div>

                {/* Password Input */}
                <div className="field-group">
                  <label htmlFor="auth-password">Password</label>
                  <div className="input-with-icon">
                    <Lock size={16} className="input-icon" />
                    <input 
                      id="auth-password"
                      type={showPassword ? 'text' : 'password'} 
                      autoComplete="current-password"
                      placeholder="Enter your account password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      className={`input-text ${errors.password ? 'has-error' : ''}`}
                    />
                    <button 
                      type="button" 
                      onClick={() => setShowPassword(!showPassword)}
                      className="password-toggle-btn"
                      aria-label={showPassword ? 'Hide password' : 'Show password'}
                    >
                      {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                  {errors.password && <span className="field-error-msg">{errors.password}</span>}
                </div>

                {/* Submit Button */}
                <button 
                  type="submit" 
                  className="btn btn-primary btn-large btn-full"
                  disabled={submitting}
                >
                  {submitting ? (
                    <>
                      <Loader2 size={18} className="spin" />
                      <span>Signing In...</span>
                    </>
                  ) : (
                    <span>Sign In to System</span>
                  )}
                </button>
              </form>

              <p className="auth-switch-foot">
                Don&apos;t have an account?{' '}
                <button type="button" className="auth-link-btn" onClick={() => switchMode('register')}>
                  Create a new account
                </button>
              </p>
            </>
          ) : (
            <>
              <form className="auth-form-body" onSubmit={handleRegisterSubmit} noValidate>
                {/* Username */}
                <div className="field-group">
                  <label htmlFor="reg-username">Username *</label>
                  <div className="input-with-icon">
                    <UserRound size={16} className="input-icon" />
                    <input
                      id="reg-username"
                      type="text"
                      autoComplete="username"
                      placeholder="e.g. clinician_user"
                      value={username}
                      onChange={(e) => setUsername(e.target.value)}
                      className={`input-text ${errors.username ? 'has-error' : ''}`}
                    />
                  </div>
                  {errors.username && <span className="field-error-msg">{errors.username}</span>}
                </div>

                {/* Email */}
                <div className="field-group">
                  <label htmlFor="reg-email">Email Address *</label>
                  <div className="input-with-icon">
                    <Mail size={16} className="input-icon" />
                    <input
                      id="reg-email"
                      type="email"
                      autoComplete="email"
                      placeholder="e.g. name@example.com"
                      value={signupEmail}
                      onChange={(e) => setSignupEmail(e.target.value)}
                      className={`input-text ${errors.signupEmail ? 'has-error' : ''}`}
                    />
                  </div>
                  {errors.signupEmail && <span className="field-error-msg">{errors.signupEmail}</span>}
                </div>

                {/* First & Last Name */}
                <div className="auth-name-row">
                  <div className="field-group">
                    <label htmlFor="reg-first">First Name</label>
                    <input
                      id="reg-first"
                      type="text"
                      autoComplete="given-name"
                      placeholder="First name"
                      value={firstName}
                      onChange={(e) => setFirstName(e.target.value)}
                      className="input-text"
                    />
                  </div>
                  <div className="field-group">
                    <label htmlFor="reg-last">Last Name</label>
                    <input
                      id="reg-last"
                      type="text"
                      autoComplete="family-name"
                      placeholder="Last name"
                      value={lastName}
                      onChange={(e) => setLastName(e.target.value)}
                      className="input-text"
                    />
                  </div>
                </div>

                {/* Organization (optional) */}
                <div className="field-group">
                  <label htmlFor="reg-org">Clinic / Institution (Optional)</label>
                  <div className="input-with-icon">
                    <Building2 size={16} className="input-icon" />
                    <input
                      id="reg-org"
                      type="text"
                      placeholder="e.g. Pediatric Research Lab"
                      value={organization}
                      onChange={(e) => setOrganization(e.target.value)}
                      className="input-text"
                    />
                  </div>
                </div>

                {/* Password */}
                <div className="field-group">
                  <label htmlFor="reg-password">Password *</label>
                  <div className="input-with-icon">
                    <Lock size={16} className="input-icon" />
                    <input
                      id="reg-password"
                      type={showSignupPassword ? 'text' : 'password'}
                      autoComplete="new-password"
                      placeholder="Minimum 8 characters"
                      value={signupPassword}
                      onChange={(e) => setSignupPassword(e.target.value)}
                      className={`input-text ${errors.signupPassword ? 'has-error' : ''}`}
                    />
                    <button
                      type="button"
                      onClick={() => setShowSignupPassword(!showSignupPassword)}
                      className="password-toggle-btn"
                      aria-label={showSignupPassword ? 'Hide password' : 'Show password'}
                    >
                      {showSignupPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                  {errors.signupPassword ? (
                    <span className="field-error-msg">{errors.signupPassword}</span>
                  ) : (
                    <span className="field-help-hint">Use at least 8 characters (avoid common words or numbers only).</span>
                  )}
                </div>

                {/* Confirm Password */}
                <div className="field-group">
                  <label htmlFor="reg-confirm">Confirm Password *</label>
                  <div className="input-with-icon">
                    <Lock size={16} className="input-icon" />
                    <input
                      id="reg-confirm"
                      type={showSignupPassword ? 'text' : 'password'}
                      autoComplete="new-password"
                      placeholder="Re-enter your password"
                      value={confirmPassword}
                      onChange={(e) => setConfirmPassword(e.target.value)}
                      className={`input-text ${errors.confirmPassword ? 'has-error' : ''}`}
                    />
                  </div>
                  {errors.confirmPassword && <span className="field-error-msg">{errors.confirmPassword}</span>}
                </div>

                {/* Submit Button */}
                <button
                  type="submit"
                  className="btn btn-primary btn-large btn-full"
                  disabled={submitting}
                >
                  {submitting ? (
                    <>
                      <Loader2 size={18} className="spin" />
                      <span>Creating Account...</span>
                    </>
                  ) : (
                    <span>Create Account &amp; Sign In</span>
                  )}
                </button>
              </form>

              <p className="auth-switch-foot">
                Already have an account?{' '}
                <button type="button" className="auth-link-btn" onClick={() => switchMode('login')}>
                  Sign in here
                </button>
              </p>
            </>
          )}

        </div>
      </main>

    </div>
  );
}
