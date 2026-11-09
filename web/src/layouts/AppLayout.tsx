import React from 'react';
import { Outlet } from 'react-router-dom';
import { Navbar } from '../components/layout/Navbar';

export const AppLayout: React.FC = () => {
  return (
    <div className="relative min-h-screen bg-[#050507] text-white overflow-x-hidden selection:bg-[#D99F24]/30 font-sans">
      <Navbar />

      {/* Main Body Workspace */}
      <main className="relative z-10 w-full max-w-7xl mx-auto px-6 py-8 pb-16">
        <Outlet />
      </main>
    </div>
  );
};

export default AppLayout;
