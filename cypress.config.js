const { defineConfig } = require('cypress')

module.exports = defineConfig({
  e2e: {
    baseUrl: 'https://fcqbrowser.netlify.app',
    setupNodeEvents(on, config) {
      // implement node event listeners here
    },
  },
})
