"use client";

import { useState } from "react";
import { summarizeText } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Slider } from "@/components/ui/slider";
import { motion } from "framer-motion";
import { FileText, ArrowRight, AlignLeft, CheckCircle2 } from "lucide-react";

export default function MedSumTab() {
    const [text, setText] = useState("");
    const [maxLength, setMaxLength] = useState([64]);
    const [loading, setLoading] = useState(false);
    const [summary, setSummary] = useState("");

    const handleSummarize = async () => {
        if (!text.trim()) return;
        setLoading(true);
        try {
            const data = await summarizeText(text, maxLength[0], 'greedy');
            setSummary(data.summary);
        } catch (err) {
            console.error(err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="space-y-8">
            <div className="grid lg:grid-cols-2 gap-8 h-full">
                <div className="space-y-6 flex flex-col h-full">
                    <div className="space-y-4 flex-grow">
                        <div className="flex justify-between items-center">
                            <label className="text-sm font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
                                <AlignLeft className="w-4 h-4 text-pink-400" /> Source Text
                            </label>
                            <span className="text-xs font-mono text-slate-500 bg-slate-900 px-2 py-1 rounded border border-slate-800">
                                {text.split(/\s+/).filter(w => w).length} tokens
                            </span>
                        </div>
                        <Textarea
                            placeholder="Results from the clinical trial showed..."
                            value={text}
                            onChange={(e) => setText(e.target.value)}
                            rows={12}
                            className="bg-slate-900 border-slate-700 text-slate-100 placeholder:text-slate-600 focus:border-pink-500 focus:ring-pink-500/20 text-sm font-mono resize-none rounded-xl h-[400px]"
                        />
                    </div>

                    <div className="space-y-6 p-6 border border-slate-800 rounded-2xl bg-black/20">
                        <div className="space-y-4">
                            <div className="flex justify-between text-sm text-slate-300">
                                <span className="flex items-center gap-2">Summary Length</span>
                                <span className="font-mono text-pink-400 border border-pink-500/30 px-2 py-0.5 rounded bg-pink-500/10">{maxLength[0]}</span>
                            </div>
                            <Slider
                                value={maxLength}
                                onValueChange={setMaxLength}
                                max={128}
                                min={20}
                                step={4}
                                className="accent-pink-500"
                            />
                        </div>

                        <Button
                            onClick={handleSummarize}
                            disabled={loading || !text.trim()}
                            className="w-full bg-pink-600 hover:bg-pink-500 text-white font-bold py-6 text-lg rounded-xl shadow-[0_0_20px_rgba(236,72,153,0.3)] hover:shadow-[0_0_30px_rgba(236,72,153,0.5)] transition-all"
                        >
                            {loading ? "Processing..." : "Summarize Text"}
                        </Button>
                    </div>
                </div>

                <div className="space-y-4 flex flex-col h-full">
                    <label className="text-sm font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
                        <FileText className="w-4 h-4 text-pink-400" /> Executive Summary
                    </label>
                    <div className="flex-grow p-1 rounded-2xl bg-gradient-to-br from-pink-500/20 to-indigo-500/20">
                        <div className="h-full bg-slate-950/90 rounded-xl p-8 backdrop-blur-sm relative overflow-hidden">
                            {summary ? (
                                <motion.div
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                    className="relative z-10"
                                >
                                    {summary.includes('•') ? (
                                        <ul className="space-y-4">
                                            {summary.split('•').filter(s => s.trim()).map((pt, i) => (
                                                <motion.li
                                                    initial={{ x: 20, opacity: 0 }}
                                                    animate={{ x: 0, opacity: 1 }}
                                                    transition={{ delay: i * 0.1 }}
                                                    key={i}
                                                    className="flex gap-4 text-slate-200"
                                                >
                                                    <div className="mt-1 min-w-[20px]">
                                                        <CheckCircle2 className="w-5 h-5 text-pink-500" />
                                                    </div>
                                                    <span className="leading-relaxed">{pt.trim()}</span>
                                                </motion.li>
                                            ))}
                                        </ul>
                                    ) : (
                                        <p className="text-slate-200 leading-relaxed whitespace-pre-wrap text-lg">
                                            {summary}
                                        </p>
                                    )}
                                </motion.div>
                            ) : (
                                <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-700 z-0">
                                    <ArrowRight className="w-16 h-16 opacity-10 mb-4" />
                                    <span className="italic">Summary will appear here...</span>
                                </div>
                            )}

                            {/* Decorative blobs */}
                            <div className="absolute top-0 right-0 w-64 h-64 bg-pink-600/10 rounded-full blur-3xl -translate-y-1/2 translate-x-1/2 pointer-events-none"></div>
                            <div className="absolute bottom-0 left-0 w-48 h-48 bg-indigo-600/10 rounded-full blur-3xl translate-y-1/2 -translate-x-1/2 pointer-events-none"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
