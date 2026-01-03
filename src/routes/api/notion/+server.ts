/**
 * Notion API endpoint for saving session data
 */

import { json } from '@sveltejs/kit';
import type { RequestHandler } from './$types';

interface RepData {
	rep: number;
	peakVelocity: number;
	averagePower: number;
	peakPower: number;
	workDone: number;
	timestamp: number;
}

interface SessionPayload {
	reps: RepData[];
	bellMass: number;
	timestamp: number;
}

export const POST: RequestHandler = async ({ request }) => {
	const NOTION_TOKEN = process.env.NOTION_TOKEN || import.meta.env.VITE_NOTION_TOKEN;
	const NOTION_DB_ID = process.env.NOTION_DB_ID || import.meta.env.VITE_NOTION_DB_ID;

	if (!NOTION_TOKEN || !NOTION_DB_ID) {
		return json({ error: 'Notion not configured' }, { status: 400 });
	}

	try {
		const payload: SessionPayload = await request.json();

		// Calculate session summary
		const totalReps = payload.reps.length;
		const avgVelocity = totalReps > 0
			? payload.reps.reduce((sum, r) => sum + r.peakVelocity, 0) / totalReps
			: 0;
		const avgPower = totalReps > 0
			? payload.reps.reduce((sum, r) => sum + r.averagePower, 0) / totalReps
			: 0;
		const totalWork = payload.reps.reduce((sum, r) => sum + r.workDone, 0);
		const peakVelocity = Math.max(...payload.reps.map(r => r.peakVelocity), 0);
		const peakPower = Math.max(...payload.reps.map(r => r.peakPower), 0);

		// Create Notion page
		const response = await fetch('https://api.notion.com/v1/pages', {
			method: 'POST',
			headers: {
				'Authorization': `Bearer ${NOTION_TOKEN}`,
				'Content-Type': 'application/json',
				'Notion-Version': '2022-06-28'
			},
			body: JSON.stringify({
				parent: { database_id: NOTION_DB_ID },
				properties: {
					'Name': {
						title: [
							{
								text: {
									content: `Snatch Session - ${new Date(payload.timestamp).toLocaleDateString()}`
								}
							}
						]
					},
					'Date': {
						date: {
							start: new Date(payload.timestamp).toISOString()
						}
					},
					'Bell Mass (kg)': {
						number: payload.bellMass
					},
					'Total Reps': {
						number: totalReps
					},
					'Avg Velocity (m/s)': {
						number: Math.round(avgVelocity * 100) / 100
					},
					'Peak Velocity (m/s)': {
						number: Math.round(peakVelocity * 100) / 100
					},
					'Avg Power (W)': {
						number: Math.round(avgPower)
					},
					'Peak Power (W)': {
						number: Math.round(peakPower)
					},
					'Total Work (J)': {
						number: Math.round(totalWork)
					}
				},
				children: [
					{
						object: 'block',
						type: 'heading_2',
						heading_2: {
							rich_text: [{ type: 'text', text: { content: 'Rep Details' } }]
						}
					},
					{
						object: 'block',
						type: 'table',
						table: {
							table_width: 5,
							has_column_header: true,
							has_row_header: false,
							children: [
								{
									type: 'table_row',
									table_row: {
										cells: [
											[{ type: 'text', text: { content: 'Rep' } }],
											[{ type: 'text', text: { content: 'Peak Vel' } }],
											[{ type: 'text', text: { content: 'Avg Power' } }],
											[{ type: 'text', text: { content: 'Peak Power' } }],
											[{ type: 'text', text: { content: 'Work' } }]
										]
									}
								},
								...payload.reps.slice(0, 100).map(rep => ({
									type: 'table_row' as const,
									table_row: {
										cells: [
											[{ type: 'text' as const, text: { content: rep.rep.toString() } }],
											[{ type: 'text' as const, text: { content: `${rep.peakVelocity.toFixed(2)} m/s` } }],
											[{ type: 'text' as const, text: { content: `${Math.round(rep.averagePower)} W` } }],
											[{ type: 'text' as const, text: { content: `${Math.round(rep.peakPower)} W` } }],
											[{ type: 'text' as const, text: { content: `${Math.round(rep.workDone)} J` } }]
										]
									}
								}))
							]
						}
					}
				]
			})
		});

		if (!response.ok) {
			const error = await response.text();
			console.error('Notion API error:', error);
			return json({ error: 'Notion API error' }, { status: response.status });
		}

		const result = await response.json();
		return json({ success: true, pageId: result.id });

	} catch (error) {
		console.error('Notion post error:', error);
		return json({ error: 'Internal error' }, { status: 500 });
	}
};
