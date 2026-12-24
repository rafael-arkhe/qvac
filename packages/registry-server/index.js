'use strict'

const Scripts = require('./scripts')
const RegistryConfig = require('./lib/config')
const HttpRegistrationServer = require('./lib/http-registration-server')
const httpRegistrationSchema = require('./lib/http-registration-schema')
const constants = require('./shared/constants')
const env = require('./utils/env')

module.exports = {
  RegistryConfig,
  HttpRegistrationServer,
  httpRegistrationSchema,
  constants,
  env,
  Scripts
}
