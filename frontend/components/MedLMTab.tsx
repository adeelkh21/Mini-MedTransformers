"use client";

import { useState } from "react";
import { generateText } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Slider } from "@/components/ui/slider";
import { motion } from "framer-motion";
import { Sparkles, Zap, Thermometer } from "lucide-react";

export default function MedLMTab() {
    const [prompt, setPrompt] = useState("");
    const [maxTokens, setMaxTokens] = useState([50]);
    const [temperature, setTemperature] = useState([0.7]);
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState<string>("");
    const [tokensGen, setTokensGen] = useState(0);

    const handleGenerate = async () => {
        if (!prompt.trim()) return;
        setLoading(true);
        try {
            const data = await generateText(prompt, maxTokens[0], temperature[0], 50);
            setResult(data.generated_text);
            setTokensGen(data.tokens_generated);
        } catch (err) {
            console.error(err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="grid lg:grid-cols-2 gap-8">
            <div className="space-y-8">
                <div className="space-y-4">
                    <label className="text-sm font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
                        <Sparkles className="w-4 h-4 text-indigo-400" /> Input Prompt
                    </label>
                    <Textarea
                        placeholder="Diabetes is a condition where..."
                        value={prompt}
                        onChange={(e) => setPrompt(e.target.value)}
                        rows={6}
                        className="bg-slate-900 border-slate-700 text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:ring-indigo-500/20 text-lg resize-none rounded-xl font-mono"
                    />
                </div>

                <div className="space-y-6 p-6 border border-slate-800 rounded-2xl bg-black/20">
                    <div className="space-y-4">
                        <div className="flex justify-between text-sm text-slate-300">
                            <span className="flex items-center gap-2"><Zap className="w-4 h-4 text-yellow-500" /> Max Tokens</span>
                            <span className="font-mono text-indigo-400 border border-indigo-500/30 px-2 py-0.5 rounded bg-indigo-500/10">{maxTokens[0]}</span>
                        </div>
                        <Slider
                            value={maxTokens}
                            onValueChange={setMaxTokens}
                            max={100}
                            min={10}
                            step={5}
                            className="accent-indigo-500"
                        />
                    </div>

                    <div className="space-y-4">
                        <div className="flex justify-between text-sm text-slate-300">
                            <span className="flex items-center gap-2"><Thermometer className="w-4 h-4 text-red-500" /> Temperature</span>
                            <span className="font-mono text-indigo-400 border border-indigo-500/30 px-2 py-0.5 rounded bg-indigo-500/10">{temperature[0]}</span>
                        </div>
                        <Slider
                            value={temperature}
                            onValueChange={setTemperature}
                            max={1.5}
                            min={0.1}
                            step={0.1}
                        />
                    </div>
                </div>

                <Button
                    onClick={handleGenerate}
                    disabled={loading || !prompt.trim()}
                    className="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-bold py-6 text-lg rounded-xl shadow-[0_0_20px_rgba(99,102,241,0.3)] hover:shadow-[0_0_30px_rgba(99,102,241,0.5)] transition-all"
                >
                    {loading ? (
                        <div className="flex items-center gap-2">
                            <motion.div animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 2, ease: "linear" }}>
                                <Sparkles className="w-5 h-5" />
                            </motion.div>
                            <span>Imagining...</span>
                        </div>
                    ) : "Generate Completion"}
                </Button>
            </div>

            <div className="space-y-4">
                <label className="text-sm font-semibold text-slate-300 uppercase tracking-wider">Model Output</label>
                <div className="relative h-full min-h-[400px]">
                    <div className="absolute inset-0 bg-slate-950 rounded-2xl border border-slate-800 shadow-inner overflow-hidden">
                        <div className="absolute top-0 left-0 right-0 h-8 bg-slate-900 border-b border-slate-800 flex items-center px-4 gap-2">
                            <div className="w-3 h-3 rounded-full bg-red-500/20 border border-red-500/50"></div>
                            <div className="w-3 h-3 rounded-full bg-yellow-500/20 border border-yellow-500/50"></div>
                            <div className="w-3 h-3 rounded-full bg-green-500/20 border border-green-500/50"></div>
                        </div>
                        <div className="p-6 pt-12 font-mono text-sm leading-relaxed overflow-y-auto h-full text-slate-300">
                            {prompt && <span className="opacity-50">{prompt}</span>}
                            {result && (
                                <motion.span
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                    className="text-indigo-400 font-semibold shadow-[0_0_10px_rgba(129,140,248,0.2)]"
                                >
                                    {result}
                                    <motion.span
                                        animate={{ opacity: [0, 1, 0] }}
                                        transition={{ repeat: Infinity, duration: 0.8 }}
                                        className="inline-block w-2 h-4 bg-indigo-500 ml-1 align-middle"
                                    />
                                </motion.span>
                            )}
                            {!prompt && !result && (
                                <div className="h-full flex flex-col items-center justify-center text-slate-700 gap-4">
                                    <Sparkles className="w-12 h-12 opacity-20" />
                                    <span className="italic">AI is waiting for input...</span>
                                </div>
                            )}
                        </div>
                        {tokensGen > 0 && (
                            <div className="absolute bottom-2 right-4 text-xs font-mono text-indigo-500/50 bg-black/40 px-2 py-1 rounded">
                                {tokensGen} tokens generated
                            </div>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
}
