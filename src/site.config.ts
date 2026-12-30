import type { SiteConfig } from '~/types'

const config: SiteConfig = {
  // Absolute URL to the root of your published site, used for generating links and sitemaps.
  site: 'https://adamcseresznye.github.io',
  // The name of your site, used in the title and for SEO.
  title: 'Adam Cseresznye',
  // The description of your site, used for SEO and RSS feed.
  description:
    'Mass spectrometry scientist, consultant and hobby scientific software developer for analytical chemistry and biotech applications. Based in San Francisco.',
  // The author of the site, used in the footer, SEO, and RSS feed.
  author: 'Adam Cseresznye',
  // Keywords for SEO, used in the meta tags.
  tags: ['Adam Cseresznye', 'machine learning', 'analytical chemistry'],
  // Path to the image used for generating social media previews.
  // Needs to be a square JPEG file due to limitations of the social card generator.
  // Try https://squoosh.app/ to easily convert images to JPEG.
  socialCardAvatarImage: './src/content/avatar.jpg',
  // Font imported from @fontsource or elsewhere, used for the entire site.
  // To change this see src/styles/global.css and import a different font.
  font: 'IBM Plex Mono',
  // For pagination, the number of posts to display per page.
  // The homepage will display half this number in the "Latest Posts" section.
  pageSize: 6,
  // Whether Astro should resolve trailing slashes in URLs or not.
  // This value is used in the astro.config.mjs file and in the "Search" component to make sure pagefind links match this setting.
  // It is not recommended to change this, since most links existing in the site currently do not have trailing slashes.
  trailingSlashes: false,
  // The navigation links to display in the header.
  navLinks: [
    {
      name: 'Home',
      url: '/',
    },
    {
      name: 'Scientific research',
      url: '/scientific-research',
    },
    {
      name: 'Projects',
      url: '/projects',
    },
    {
      name: 'Blog',
      url: '/posts',
    },
  ],
  // The theming configuration for the site.
  themes: {
    // The theming mode. One of "single" | "select" | "light-dark-auto".
    mode: 'single',
    // The default theme identifier, used when themeMode is "select" or "light-dark-auto".
    // Make sure this is one of the themes listed in `themes` or "auto" for "light-dark-auto" mode.
    default: 'vesper',
    // Shiki themes to bundle with the site.
    // https://expressive-code.com/guides/themes/#using-bundled-themes
    // These will be used to theme the entire site along with syntax highlighting.
    // To use light-dark-auto mode, only include a light and a dark theme in that order.
    include: ['vesper'],
    // Optional overrides for specific themes to customize colors.
    // Their values can be either a literal color (hex, rgb, hsl) or another theme key.
    // See themeKeys list in src/types.ts for available keys to override and reference.
    overrides: {
      // Azulene-inspired dark palette: near-black, off-white, orange accent
      vesper: {
        background: '#020202',
        foreground: '#ededed',
        accent: '#fe6a00',
        heading1: '#ffffff',
        heading2: '#ffffff',
        heading3: '#ffffff',
        heading4: '#ffffff',
        heading5: '#ffffff',
        heading6: '#ffffff',
        list: '#f77219',
        separator: '#222222',
        italic: '#eeeeee',
        link: '#fe6a00',
        note: '#00d2ef',
        tip: '#00d294',
        important: '#c07eff',
        caution: '#fac800',
        warning: '#ff6568',
        blue: '#00d2ef',
        green: '#00d294',
        red: '#ff6568',
        yellow: '#fac800',
        magenta: '#c07eff',
        cyan: '#00d2ef',
      },
    },
  },
  // Social links to display in the footer.
  socialLinks: {
    github: 'https://github.com/adamcseresznye',
    email: 'acseresznye@outlook.com',
    linkedin: 'https://www.linkedin.com/in/adam-cseresznye',
    twitter: 'https://twitter.com/csenye22',
    rss: true, // Set to true to include an RSS feed link in the footer
  },
  // Configuration for Giscus comments.
  // To set up Giscus, follow the instructions at https://giscus.app/
  // You'll need a GitHub repository with discussions enabled and the Giscus app installed.
  // Take the values from the generated script tag at https://giscus.app and fill them in here.
  // IMPORTANT: Update giscus.json in the root of the project with your own website URL
  // If you don't want to use Giscus, set this to undefined.
  giscus: undefined,
  // These are characters available for the character chat feature.
  // To add your own character, add an image file to the top-level `/public` directory
  // Make sure to compress the image to a web-friendly size (<100kb)
  // Try using the excellent https://squoosh.app web app for creating small webp files
  characters: {
    owl: '/owl.webp',
    unicorn: '/unicorn.webp',
    duck: '/duck.webp',
  },
}

export default config
