/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{html,js,svelte,ts}'],
  theme: {
    extend: {
      colors: {
        oxblood: {
          DEFAULT: '#722f37',
          light: '#8b3a44',
          dark: '#5a252c'
        }
      }
    }
  },
  plugins: []
};
