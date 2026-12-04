module.exports = {
  plugins: {
    'postcss-import': {
      path: ['assets/css', 'themes/eureka/assets/css'],
    },
    'tailwindcss': { config: './themes/eureka/assets/css/tailwind.config.js' },
    'autoprefixer': {},
  },
}