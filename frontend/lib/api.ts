import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000/api';

const api = axios.create({
    baseURL: API_BASE_URL,
    headers: {
        'Content-Type': 'application/json',
    },
});

export interface MedQResponse {
    category: string;
    confidence: number;
    all_scores: Record<string, number>;
}

export interface MedLMResponse {
    generated_text: string;
    tokens_generated: number;
}

export interface MedSumResponse {
    summary: string;
    metrics?: Record<string, number>;
}

export const analyzeText = async (text: string): Promise<MedQResponse> => {
    const response = await api.post<MedQResponse>('/classify', { text });
    return response.data;
};

export const generateText = async (
    prompt: string,
    max_tokens: number,
    temperature: number,
    top_k: number
): Promise<MedLMResponse> => {
    const response = await api.post<MedLMResponse>('/generate', {
        prompt,
        max_tokens,
        temperature,
        top_k,
        strategy: 'sample'
    });
    return response.data;
};

export const summarizeText = async (
    text: string,
    max_length: number,
    method: string
): Promise<MedSumResponse> => {
    const response = await api.post<MedSumResponse>('/summarize', {
        text,
        max_length,
        method
    });
    return response.data;
};

export const checkHealth = async () => {
    try {
        const response = await api.get('/health');
        return response.data;
    } catch (error) {
        console.error("Health check failed:", error);
        return { status: "offline" };
    }
};
