import React, { useEffect, useState } from 'react';
import { LogOut, Menu, X, FlaskConical } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { DEMO_MODE } from '../../config/config';
import Logo from '../common/Logo';

// Shared shell for all three dashboards. Sidebar items switch between focused views.
export default function DashboardLayout({ navItems, children }) {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false); // mobile sidebar
  const [busy, setBusy] = useState(false);
  const [activeView, setActiveView] = useState(() => {
    const requestedView = window.location.hash.slice(1);
    return navItems.some(({ id }) => id === requestedView) ? requestedView : navItems[0]?.id;
  });

  useEffect(() => {
    const handleViewChange = (event) => {
      if (navItems.some(({ id }) => id === event.detail)) setActiveView(event.detail);
    };
    window.addEventListener('dashboard:navigate', handleViewChange);
    return () => window.removeEventListener('dashboard:navigate', handleViewChange);
  }, [navItems]);

  const handleLogout = async () => { setBusy(true); await logout(); };
  const visibleChildren = React.Children.map(children, (child) => {
    if (!React.isValidElement(child) || child.type !== 'section') return child;
    const view = child.props['data-view'] || child.props.id;
    return React.cloneElement(child, { hidden: view !== activeView });
  });

  return (
    <>
      {DEMO_MODE && (
        <div className="demo-banner" role="note">
          <FlaskConical size={14} aria-hidden="true" style={{ verticalAlign: '-2px' }} /> DEMO MODE: synthetic data and a simulated login. Not real authentication.
        </div>
      )}
      <div className="shell">
        <aside className={`sidebar ${open ? 'open' : ''}`} aria-label="Sidebar">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <Logo />
            <button className="toggle menu-btn" style={{ position: 'static', color: 'var(--text-primary)' }} onClick={() => setOpen(false)} aria-label="Close menu"><X size={20} /></button>
          </div>
          <nav className="nav" aria-label="Dashboard sections">
            {navItems.map(({ id, label, icon: Icon }) => (
              <a key={id} href={`#${id}`} className={activeView === id ? 'active' : ''}
                aria-current={activeView === id ? 'page' : undefined}
                onClick={(event) => { event.preventDefault(); setActiveView(id); setOpen(false); window.history.replaceState(null, '', `#${id}`); }}>
                <Icon size={18} aria-hidden="true" /> {label}
              </a>
            ))}
          </nav>
          <p className="side-user">Research-assistance tool. Results are not a medical diagnosis.</p>
        </aside>
        <div className={`scrim ${open ? 'open' : ''}`} onClick={() => setOpen(false)} aria-hidden="true" />

        <div>
          <header className="topbar">
            <div className="who">
              <button className="toggle menu-btn" style={{ position: 'static' }} onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={20} /></button>
              <span className="name">{user.name}</span>
              <span className="badge">{user.role}</span>
            </div>
            <button className="btn btn-ghost" onClick={handleLogout} disabled={busy}>
              <LogOut size={16} aria-hidden="true" /> Log out
            </button>
          </header>
          <main className="content" data-active-view={activeView} onClick={(event) => {
            const link = event.target.closest('a[href^="#"]');
            const requestedView = link?.getAttribute('href')?.slice(1);
            if (requestedView && navItems.some(({ id }) => id === requestedView)) setActiveView(requestedView);
          }}>{visibleChildren}</main>
        </div>
      </div>
    </>
  );
}
