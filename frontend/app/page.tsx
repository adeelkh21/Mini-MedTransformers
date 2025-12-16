"use client";

import { motion } from "framer-motion";
import ModelTabs from "@/components/ModelTabs";

export default function Home() {
  return (
    <main className="min-h-screen flex flex-col items-center py-16 px-4">
      <div className="absolute inset-0 -z-10 bg-[url('/grid.svg')] bg-center [mask-image:linear-gradient(180deg,white,rgba(255,255,255,0))]"></div>

      <motion.div
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8 }}
        className="text-center mb-12 space-y-6 max-w-4xl"
      >
        <h1 className="text-5xl md:text-7xl font-extrabold tracking-tight text-transparent bg-clip-text bg-gradient-to-r from-sky-400 via-indigo-400 to-sky-400 drop-shadow-lg pb-2">
          Mini-MedTransformers
        </h1>
        <p className="text-2xl md:text-3xl font-medium text-slate-400 mt-4 tracking-wide">
          <span className="text-sky-400">Classify</span>
          <span className="mx-3 text-slate-700">•</span>
          <span className="text-indigo-400">Generate</span>
          <span className="mx-3 text-slate-700">•</span>
          <span className="text-pink-400">Summarize</span>
        </p>
      </motion.div>

      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 0.6, delay: 0.2 }}
        className="w-full"
      >
        <ModelTabs />
      </motion.div>

      <footer className="mt-24 text-sm text-slate-500">
        Mini-MedTransformers Project &copy; {new Date().getFullYear()}
      </footer>
    </main>
  );
}
