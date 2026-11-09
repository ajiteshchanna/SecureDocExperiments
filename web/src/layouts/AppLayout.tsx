import React from 'react';
import { Outlet } from 'react-router-dom';
import { Navbar } from '../components/layout/Navbar';

export const AppLayout: React.FC = () => {
  return (
    <div className="relative flex min-h-screen flex-col justify-between overflow-x-hidden bg-[#050507] font-sans text-white selection:bg-[#D99F24]/30">
      <main className="z-10 mx-auto w-full max-w-6xl flex-1 p-6 pb-28 md:p-8 md:pb-28">
        <Outlet />
      </main>
      <Navbar />
    </div>
  );
};

export default AppLayout;
