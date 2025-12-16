"use client";

import { useState } from "react";
import { analyzeText } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Activity, BarChart2, AlertCircle } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";

const EXAMPLES = [
    "What are the symptoms of diabetes?",
    "How is hypertension diagnosed?",
    "What is the treatment for asthma?",
    "Is cystic fibrosis genetic?",
    "What causes migraines?"
];

export default function MedQTab() {
    const [input, setInput] = useState("");
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState<any>(null);
    const [error, setError] = useState<string | null>(null);

    const handleClassify = async () => {
        if (!input.trim()) return;
        setLoading(true);
        setError(null);
        try {
            const data = await analyzeText(input);
            setResult(data);
        } catch (err) {
            setError("Failed to classify text. Ensure backend is running.");
            console.error(err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="space-y-8">
            <div className="space-y-4">
                <label className="text-sm font-semibold text-slate-300 uppercase tracking-wider">Medical Query</label>
                <div className="relative">
                    <Textarea
                        placeholder="Type your medical question here..."
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        rows={4}
                        className="bg-slate-900 border-slate-700 text-slate-100 placeholder:text-slate-600 focus:border-sky-500 focus:ring-sky-500/20 text-lg resize-none rounded-xl"
                    />
                    <div className="absolute bottom-3 right-3">
                        <Activity className="w-5 h-5 text-slate-700" />
                    </div>
                </div>

                <div className="flex gap-2 flex-wrap">
                    {EXAMPLES.map((ex, i) => (
                        <button
                            key={i}
                            onClick={() => setInput(ex)}
                            className="text-xs bg-slate-800 text-slate-400 px-3 py-1.5 rounded-full hover:bg-sky-500/20 hover:text-sky-300 transition-colors border border-slate-700 hover:border-sky-500/50"
                        >
                            {ex}
                        </button>
                    ))}
                </div>
            </div>

            <Button
                onClick={handleClassify}
                disabled={loading || !input.trim()}
                className="w-full bg-sky-600 hover:bg-sky-500 text-white font-bold py-6 text-lg rounded-xl shadow-[0_0_20px_rgba(14,165,233,0.3)] hover:shadow-[0_0_30px_rgba(14,165,233,0.5)] transition-all"
            >
                {loading ? (
                    <motion.div
                        animate={{ rotate: 360 }}
                        transition={{ repeat: Infinity, duration: 1, ease: "linear" }}
                    >
                        <Activity className="w-6 h-6" />
                    </motion.div>
                ) : "Analyze Question"}
            </Button>

            <AnimatePresence>
                {error && (
                    <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                        className="bg-red-900/20 border border-red-500/50 text-red-200 p-4 rounded-lg flex items-center gap-3"
                    >
                        <AlertCircle className="w-5 h-5 text-red-500" />
                        {error}
                    </motion.div>
                )}
            </AnimatePresence>

            <AnimatePresence>
                {result && (
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="mt-6 p-6 border rounded-2xl bg-gradient-to-br from-slate-900 via-slate-900 to-sky-900/20 border-sky-500/30"
                    >
                        <div className="flex items-center gap-6 mb-6">
                            <div className="bg-sky-500/20 p-4 rounded-2xl border border-sky-500/50 shadow-[0_0_15px_rgba(14,165,233,0.3)]">
                                <BarChart2 className="w-8 h-8 text-sky-400" />
                            </div>
                            <div>
                                <h3 className="text-2xl font-bold capitalize text-white tracking-tight">{result.category}</h3>
                                <div className="flex items-center gap-2 mt-1">
                                    <div className="h-2 w-24 bg-slate-800 rounded-full overflow-hidden">
                                        <motion.div
                                            initial={{ width: 0 }}
                                            animate={{ width: `${result.confidence * 100}%` }}
                                            transition={{ duration: 1, delay: 0.2 }}
                                            className="h-full bg-sky-400"
                                        />
                                    </div>
                                    <span className="text-sm font-mono text-sky-300">{(result.confidence * 100).toFixed(1)}% Confidence</span>
                                </div>
                            </div>
                        </div>

                        <div className="space-y-3">
                            <div className="text-xs font-bold text-slate-500 uppercase tracking-widest border-b border-slate-800 pb-2">Full Probability Distribution</div>
                            <div className="grid grid-cols-2 gap-3">
                                {Object.entries(result.all_scores)
                                    .sort(([, a], [, b]) => (b as number) - (a as number))
                                    .map(([label, score], idx) => (
                                        <motion.div
                                            initial={{ opacity: 0, x: -10 }}
                                            animate={{ opacity: 1, x: 0 }}
                                            transition={{ delay: idx * 0.05 + 0.3 }}
                                            key={label}
                                            className="flex justify-between items-center text-sm p-3 bg-slate-800/50 rounded-lg border border-slate-700/50 hover:border-sky-500/30 hover:bg-slate-800 transition-colors group"
                                        >
                                            <span className="capitalize text-slate-300 group-hover:text-white transition-colors">{label}</span>
                                            <span className={`font-mono text-xs ${(score as number) > 0.5 ? 'text-sky-400 font-bold' : 'text-slate-500'}`}>
                                                {((score as number) * 100).toFixed(1)}%
                                            </span>
                                        </motion.div>
                                    ))}
                            </div>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
}
