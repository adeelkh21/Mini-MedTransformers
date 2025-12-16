"use client";

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import MedQTab from "./MedQTab";
import MedLMTab from "./MedLMTab";
import MedSumTab from "./MedSumTab";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, FileText, BrainCircuit } from "lucide-react";

const TabContentWrapper = ({ children, value }: { children: React.ReactNode, value: string }) => (
    <TabsContent value={value} className="mt-6">
        <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -20 }}
            transition={{ duration: 0.4 }}
        >
            <Card className="bg-slate-900/50 backdrop-blur-md border-slate-700/50 shadow-2xl">
                {children}
            </Card>
        </motion.div>
    </TabsContent>
);

export default function ModelTabs() {
    return (
        <div className="w-full max-w-5xl mx-auto">
            <Tabs defaultValue="medq" className="w-full">
                <TabsList className="grid w-full grid-cols-3 mb-10 bg-slate-900/50 p-2 border border-slate-700/50 rounded-2xl backdrop-blur-sm h-20">
                    <TabsTrigger
                        value="medq"
                        className="data-[state=active]:bg-sky-500 data-[state=active]:text-white text-lg h-full transition-all duration-300 rounded-xl group"
                    >
                        <div className="flex items-center justify-center gap-3">
                            <Activity className="w-6 h-6 group-data-[state=active]:scale-110 transition-transform" />
                            <span className="font-medium">MedQ</span>
                        </div>
                    </TabsTrigger>
                    <TabsTrigger
                        value="medlm"
                        className="data-[state=active]:bg-indigo-500 data-[state=active]:text-white text-lg h-full transition-all duration-300 rounded-xl group"
                    >
                        <div className="flex items-center justify-center gap-3">
                            <BrainCircuit className="w-6 h-6 group-data-[state=active]:scale-110 transition-transform" />
                            <span className="font-medium">MedLM</span>
                        </div>
                    </TabsTrigger>
                    <TabsTrigger
                        value="medsum"
                        className="data-[state=active]:bg-pink-500 data-[state=active]:text-white text-lg h-full transition-all duration-300 rounded-xl group"
                    >
                        <div className="flex items-center justify-center gap-3">
                            <FileText className="w-6 h-6 group-data-[state=active]:scale-110 transition-transform" />
                            <span className="font-medium">MedSum</span>
                        </div>
                    </TabsTrigger>
                </TabsList>

                <TabContentWrapper value="medq">
                    <CardHeader>
                        <CardTitle className="text-2xl text-sky-400">Classification Analysis</CardTitle>
                        <CardDescription className="text-slate-400 text-base">
                            Identify intent and category of medical queries with MiniBERT.
                        </CardDescription>
                    </CardHeader>
                    <CardContent>
                        <MedQTab />
                    </CardContent>
                </TabContentWrapper>

                <TabContentWrapper value="medlm">
                    <CardHeader>
                        <CardTitle className="text-2xl text-indigo-400">Generative Intelligence</CardTitle>
                        <CardDescription className="text-slate-400 text-base">
                            Generate contextual medical text with MiniGPT.
                        </CardDescription>
                    </CardHeader>
                    <CardContent>
                        <MedLMTab />
                    </CardContent>
                </TabContentWrapper>

                <TabContentWrapper value="medsum">
                    <CardHeader>
                        <CardTitle className="text-2xl text-pink-400">Clinical Summarization</CardTitle>
                        <CardDescription className="text-slate-400 text-base">
                            Condense complex medical texts into key points with MiniT5.
                        </CardDescription>
                    </CardHeader>
                    <CardContent>
                        <MedSumTab />
                    </CardContent>
                </TabContentWrapper>
            </Tabs>
        </div>
    );
}
