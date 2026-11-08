import React from 'react';
import { Outlet } from 'react-router-dom';
import { Navbar } from '../components/layout/Navbar';

export const AppLayout: React.FC = () => {
  return (
    <div className="relative min-h-screen bg-[#030305] text-white overflow-x-hidden selection:bg-red-600/30 font-sans">

      {/* Left red edge laser glow */}
      <div className="fixed top-0 -left-32 w-80 h-full bg-red-600/10 blur-[120px] pointer-events-none z-0" />
      {/* Right red edge laser glow */}
      <div className="fixed top-0 -right-32 w-80 h-full bg-red-600/10 blur-[120px] pointer-events-none z-0" />

      {/* Top corner red flares */}
      <div className="fixed top-0 left-0 w-96 h-32 bg-gradient-to-br from-red-600/8 to-transparent pointer-events-none z-0" />
      <div className="fixed top-0 right-0 w-96 h-32 bg-gradient-to-bl from-red-600/8 to-transparent pointer-events-none z-0" />

      {/* Sticky Top Navigation Bar */}
      <Navbar />

      {/* Main Body Workspace */}
      <main className="relative z-10 w-full max-w-7xl mx-auto px-6 py-8 pb-16">
        <Outlet />
      </main>
    </div>
  );
};

export default AppLayout;
