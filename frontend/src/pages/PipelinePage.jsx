import React from 'react';
import Navbar from '../components/Navbar';
import PipelineOverview from '../components/PipelineOverview';
import Footer from '../components/Footer';

export default function PipelinePage() {
  return (
    <div className="app-wrapper">
      <Navbar />
      <main className="main-content">
        <PipelineOverview />
      </main>
      <Footer />
    </div>
  );
}
